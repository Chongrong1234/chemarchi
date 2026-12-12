"""Unified closed-loop trainer supporting both Track A (DeMol) and Track B (GotenNet)."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

from ..config import ExperimentConfig
from ..constants import TARGET_NAMES
from ..geometry.ops import clash_loss, zero_center_pos
from .dist import DistContext, atomic_torch_save
from .ema import EMA, build_linear_warmup_decay_scheduler
from .losses import (
    MultiTaskLoss,
    TargetStandardizer,
    compute_geometry_supervision_loss,
    compute_plane_tau_error_sums,
)


class ClosedLoopTrainer:
    """Production closed-loop trainer for both ``DeMolTrack`` and ``GotenTrack``."""

    NO_DECAY_TOKENS: tuple[str, ...] = ("bias", "ln_", "layer_norm", "norm", "emb", "A_na")

    def __init__(
        self,
        model: nn.Module,
        exp_cfg: ExperimentConfig,
        *,
        standardizer: TargetStandardizer | None = None,
        dist_ctx: DistContext | None = None,
        ddp_find_unused: bool = False,
    ) -> None:
        self.exp_cfg = exp_cfg
        self.cfg = exp_cfg.train
        self.refine_cfg = exp_cfg.refine
        self.loss_cfg = exp_cfg.loss
        self.standardizer = standardizer
        self.target_names = tuple(TARGET_NAMES[i] for i in self.loss_cfg.target_indices)

        if dist_ctx is None:
            self.ctx = DistContext(
                ddp=False,
                rank=0,
                local_rank=0,
                world_size=1,
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )
        else:
            self.ctx = dist_ctx

        self.device = self.ctx.device
        self.raw_model = model.to(self.device)
        if self.ctx.ddp:
            if self.device.type == "cuda":
                self.model: nn.Module = DistributedDataParallel(
                    self.raw_model,
                    device_ids=[self.ctx.local_rank],
                    output_device=self.ctx.local_rank,
                    find_unused_parameters=ddp_find_unused,
                    broadcast_buffers=False,
                )
            else:
                self.model = DistributedDataParallel(
                    self.raw_model,
                    find_unused_parameters=ddp_find_unused,
                    broadcast_buffers=False,
                )
        else:
            self.model = self.raw_model

        self.criterion = MultiTaskLoss(self.loss_cfg)
        self.optimizer = self._build_optimizer()
        self.scheduler = build_linear_warmup_decay_scheduler(self.optimizer, self.cfg)
        self.ema = EMA(self.raw_model, self.cfg.ema_decay) if self.cfg.ema_decay > 0 else None

        self.amp_dtype: torch.dtype | None = {
            "none": None,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }[self.cfg.amp]
        self.scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=(self.cfg.amp == "fp16" and self.device.type == "cuda"),
        )

        self.step = 0
        self.best_metric = math.inf
        if self.ctx.is_main:
            os.makedirs(self.cfg.out_dir, exist_ok=True)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, param in self.raw_model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or any(tok in name for tok in self.NO_DECAY_TOKENS):
                no_decay.append(param)
            else:
                decay.append(param)
        groups = [
            {"params": decay, "weight_decay": self.cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            groups,
            lr=self.cfg.lr,
            betas=self.cfg.betas,
            eps=self.cfg.eps,
        )

    def to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, dict):
                out[k] = {
                    kk: vv.to(self.device, non_blocking=True) if torch.is_tensor(vv) else vv
                    for kk, vv in v.items()
                }
            elif torch.is_tensor(v):
                out[k] = v.to(self.device, non_blocking=True)
            else:
                out[k] = v
        return out

    def normalize_targets(self, targets: torch.Tensor) -> torch.Tensor:
        if self.standardizer is None:
            return targets
        return self.standardizer.normalize(targets)  # type: ignore[return-value]

    def current_geom_weight(self) -> float:
        t = min(1.0, self.step / max(1, self.cfg.total_steps))
        w0, w1 = self.loss_cfg.geom_w_start, self.loss_cfg.geom_w_end
        return w0 + (w1 - w0) * t

    def current_gumbel_tau(self) -> float:
        t = min(1.0, self.step / max(1, self.cfg.total_steps))
        t0, t1 = self.refine_cfg.gumbel_tau_start, self.refine_cfg.gumbel_tau_end
        return t0 + (t1 - t0) * t

    def train_step(
        self,
        batch: dict[str, Any],
        *,
        accum_scale: float = 1.0,
        do_update: bool = True,
    ) -> dict[str, float]:
        """Run one forward + backward micro-batch step."""
        self.model.train()
        batch = self.to_device(batch)
        plan = batch.pop("plan")

        atom_mask = batch["atom_mask"].bool()
        batch["pos"] = zero_center_pos(batch["pos"].float(), atom_mask)
        batch["targets"] = self.normalize_targets(batch["targets"].float())

        use_r0 = self.loss_cfg.r0_calib_w > 0.0 and self.refine_cfg.n_rounds > 0
        gumbel_tau = self.current_gumbel_tau()
        w_geom = self.current_geom_weight()

        with torch.autocast(
            self.device.type,
            dtype=self.amp_dtype,
            enabled=(self.amp_dtype is not None and self.device.type == "cuda"),
        ):
            out = self.model(
                batch,
                plan,
                gumbel_tau=gumbel_tau,
                final_mask_ratio=self.cfg.mask_ratio,
                final_coord_noise=self.cfg.coord_noise,
                compute_r0=use_r0,
                r0_detach_backbone=self.loss_cfg.r0_detach_backbone,
            )
            loss, parts = self.criterion(out, batch)

            if use_r0 and out.r0_prop is not None:
                l_r0 = self.criterion.property_loss(out.r0_prop, batch["targets"])
                loss = loss + self.loss_cfg.r0_calib_w * l_r0
                parts["r0_prop"] = float(l_r0.detach())

            if self.loss_cfg.w_clash > 0.0 and out.pos_rounds:
                l_clash = sum(
                    clash_loss(
                        pr,
                        batch["atom_class"],
                        atom_mask,
                        batch["spd"],
                        d_min=self.loss_cfg.clash_dmin,
                    )
                    for pr in out.pos_rounds
                ) / len(out.pos_rounds)
                loss = loss + self.loss_cfg.w_clash * l_clash
                parts["clash"] = float(l_clash.detach())

            if out.pos_rounds and w_geom > 0.0:
                l_geom, geom_parts = compute_geometry_supervision_loss(out, plan)
                loss = loss + w_geom * l_geom
                parts["geom"] = float(l_geom.detach())
                parts.update(geom_parts)
            else:
                parts["geom"] = 0.0

            parts["w_geom"] = w_geom
            parts["loss"] = float(loss.detach())

            with torch.no_grad():
                qm = plan["quad_mask"].bool()
                if out.dtau_rounds and bool(qm.any()):
                    parts["dtau_deg"] = float(
                        torch.rad2deg(out.dtau_rounds[-1][qm].abs().mean())
                    )
                else:
                    parts["dtau_deg"] = 0.0
                if out.head_rounds and "refine_conf" in out.head_rounds[-1] and bool(qm.any()):
                    parts["dir_conf"] = float(out.head_rounds[-1]["refine_conf"][qm].mean())
                err_sums = compute_plane_tau_error_sums(out.pos_final, plan)
                for ptype_name, (err_sum, cnt) in err_sums.items():
                    if cnt > 0:
                        parts[f"tau_err_deg_{ptype_name}"] = err_sum / cnt

        self.scaler.scale(loss * accum_scale).backward()
        if not do_update:
            parts["lr"] = self.scheduler.get_last_lr()[0]
            return parts

        if self.cfg.grad_clip > 0:
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.raw_model.parameters(), self.cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        if self.ema is not None:
            self.ema.update(self.raw_model)
        self.step += 1
        parts["lr"] = self.scheduler.get_last_lr()[0]
        return parts

    @torch.no_grad()
    def evaluate(
        self,
        loader: Iterable[dict[str, Any]],
        *,
        use_ema: bool = True,
        n_rounds_override: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate property MAE (meV), r=0 MAE, and plane-count-weighted dihedral errors."""
        swap_ema = use_ema and self.ema is not None
        if swap_ema:
            assert self.ema is not None
            self.ema.copy_to(self.raw_model)

        rounds = self.refine_cfg.n_rounds if n_rounds_override is None else n_rounds_override
        if not getattr(self.raw_model, "has_refine", False):
            rounds = 0

        try:
            self.raw_model.eval()
            loss_sum, loss_n = 0.0, 0
            coord_sq, coord_n = 0.0, 0
            dtau_sum = [0.0] * rounds
            dtau_cnt = 0
            conf_sum, conf_cnt = 0.0, 0
            tau_err_acc: dict[str, list[float]] = {}  # {name: [sum_deg, count]}
            preds: list[np.ndarray] = []
            r0_preds: list[np.ndarray] = []
            gts: list[np.ndarray] = []

            for batch in loader:
                batch = self.to_device(batch)
                plan = batch.pop("plan")
                atom_mask = batch["atom_mask"].bool()
                batch["pos"] = zero_center_pos(batch["pos"].float(), atom_mask)

                raw_targets = batch["targets"].float()
                norm_targets = self.normalize_targets(raw_targets)
                eval_batch = {**batch, "targets": norm_targets}

                # Always compute r0 readout when rounds > 0 so r0_mae works in pairs mode!
                out = self.raw_model(
                    eval_batch,
                    plan,
                    n_rounds=rounds,
                    gumbel_tau=0.0,
                    final_mask_ratio=0.0,
                    final_coord_noise=0.0,
                    compute_r0=(rounds > 0),
                    r0_detach_backbone=True,
                )

                loss, _ = self.criterion(out, eval_batch)
                b_size = int(raw_targets.shape[0])
                loss_sum += float(loss) * b_size
                loss_n += b_size

                qm = plan["quad_mask"].bool()
                q_active = int(qm.sum())
                for r_idx, dr in enumerate(out.dtau_rounds):
                    dtau_sum[r_idx] += float(dr[qm].abs().sum())
                dtau_cnt += q_active

                if out.head_rounds and "refine_conf" in out.head_rounds[-1]:
                    conf_sum += float(out.head_rounds[-1]["refine_conf"][qm].sum())
                    conf_cnt += q_active

                err_sums = compute_plane_tau_error_sums(out.pos_final, plan)
                for ptype_name, (esum, ecnt) in err_sums.items():
                    slot = tau_err_acc.setdefault(ptype_name, [0.0, 0.0])
                    slot[0] += esum
                    slot[1] += ecnt

                pred = out.prop.float()
                if self.standardizer is not None:
                    pred = self.standardizer.denormalize(pred)  # type: ignore[assignment]
                preds.append(pred.cpu().numpy())
                gts.append(raw_targets.cpu().numpy())

                if out.r0_prop is not None:
                    p0 = out.r0_prop.float()
                    if self.standardizer is not None:
                        p0 = self.standardizer.denormalize(p0)  # type: ignore[assignment]
                    r0_preds.append(p0.cpu().numpy())

                if "coord_pred" in out.aux and "coord_target" in out.aux:
                    sq = (out.aux["coord_pred"] - out.aux["coord_target"]).square().sum(dim=-1)
                    coord_sq += float((sq * atom_mask).sum())
                    coord_n += int(atom_mask.sum())
        finally:
            if swap_ema:
                assert self.ema is not None
                self.ema.restore(self.raw_model)

        pred_all = np.concatenate(preds, axis=0)
        gt_all = np.concatenate(gts, axis=0)
        ti = list(self.loss_cfg.target_indices)
        if ti and gt_all.shape[1] >= max(ti) + 1:
            pred_sel = pred_all[:, ti]
            gt_sel = gt_all[:, ti]
        else:
            pred_sel = pred_all
            gt_sel = gt_all

        with np.errstate(invalid="ignore"):
            mae_vec = np.nanmean(np.abs(pred_sel - gt_sel), axis=0)
        mae_vec = np.where(np.isfinite(mae_vec), mae_vec, 0.0)

        r0_mae_dict: dict[str, float] | None = None
        if r0_preds:
            r0_all = np.concatenate(r0_preds, axis=0)
            r0_sel = r0_all[:, ti] if (ti and gt_all.shape[1] >= max(ti) + 1) else r0_all
            with np.errstate(invalid="ignore"):
                r0_vec = np.nanmean(np.abs(r0_sel - gt_sel), axis=0)
            r0_vec = np.where(np.isfinite(r0_vec), r0_vec, 0.0)
            r0_mae_dict = {
                name: float(r0_vec[i]) for i, name in enumerate(self.target_names)
            }

        tau_err_by_type = {
            k: float(v[0] / v[1]) for k, v in tau_err_acc.items() if v[1] > 0
        }

        return {
            "loss": loss_sum / max(1, loss_n),
            "mae": {name: float(mae_vec[i]) for i, name in enumerate(self.target_names)},
            "r0_mae": r0_mae_dict,
            "mae_vector": mae_vec.tolist(),
            "coord_rmse": math.sqrt(coord_sq / max(1, coord_n)) if coord_n > 0 else 0.0,
            "dtau_deg_per_round": [
                math.degrees(s / max(1, dtau_cnt)) for s in dtau_sum
            ],
            "dir_conf": (conf_sum / conf_cnt) if conf_cnt > 0 else 0.0,
            "tau_err_deg_by_type": tau_err_by_type,
            "n": int(gt_all.shape[0]),
        }

    def fit(
        self,
        train_loader: Iterable[dict[str, Any]],
        val_loader: Iterable[dict[str, Any]] | None = None,
        *,
        log_fn: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Step-driven training loop with evaluation, EMA, early stopping, and checkpointing."""
        log = log_fn if (log_fn is not None and self.ctx.is_main) else (lambda _msg: None)
        history: list[dict[str, Any]] = []
        t0 = time.time()
        accum = max(1, int(self.cfg.accum_steps))
        no_improve = 0
        micro = 0

        if accum > 1:
            log(
                f"[train] gradient accumulation={accum}, effective batch/rank="
                f"{self.cfg.batch_size * accum}"
            )

        for batch in train_loader:
            if self.step >= self.cfg.total_steps:
                break
            micro += 1
            do_update = (micro % accum) == 0
            parts = self.train_step(batch, accum_scale=1.0 / accum, do_update=do_update)
            if not do_update:
                continue

            if self.step % self.cfg.log_every == 0:
                kv_str = " ".join(f"{k}={v:.5g}" for k, v in parts.items())
                log(f"[step {self.step}] {kv_str}")

            if val_loader is not None and self.step % self.cfg.eval_every == 0:
                metrics = self.evaluate(val_loader)
                history.append({"step": self.step, **metrics})
                mae_str = " ".join(f"{k}_mae={v:.4g}" for k, v in metrics["mae"].items())
                tau_str = " ".join(
                    f"tau_{k}={v:.2f}deg" for k, v in metrics["tau_err_deg_by_type"].items()
                )
                r0_str = ""
                if metrics["r0_mae"]:
                    r0_str = " " + " ".join(
                        f"r0_{k}_mae={v:.4g}" for k, v in metrics["r0_mae"].items()
                    )
                log(f"[val {self.step}] loss={metrics['loss']:.5g} {mae_str}{r0_str} {tau_str}")

                primary_score = next(iter(metrics["mae"].values()), metrics["loss"])
                improved = primary_score < self.best_metric
                if improved:
                    self.best_metric = primary_score
                    self.save_checkpoint(os.path.join(self.cfg.out_dir, "best.pt"), metrics=metrics)
                    self.export_ema_weights(os.path.join(self.cfg.out_dir, "ema_best.pt"))

                if self.cfg.early_stop_patience > 0:
                    no_improve = 0 if improved else (no_improve + 1)
                    if no_improve >= self.cfg.early_stop_patience:
                        log(f"[early-stop] no improvement for {no_improve} evaluations")
                        break

            if self.step % self.cfg.save_every == 0:
                self.save_checkpoint(os.path.join(self.cfg.out_dir, "last.pt"))

            if self.step >= self.cfg.total_steps:
                break

        self.save_checkpoint(os.path.join(self.cfg.out_dir, "last.pt"))
        elapsed_min = (time.time() - t0) / 60.0
        log(f"[train] finished {self.step} steps in {elapsed_min:.2f} min")
        return {"steps": self.step, "history": history}

    def save_checkpoint(self, path: str, metrics: dict[str, Any] | None = None) -> None:
        if not self.ctx.is_main:
            return
        payload: dict[str, Any] = {
            "step": self.step,
            "best_metric": self.best_metric,
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "config": self.exp_cfg.to_dict(),
            "metrics": metrics,
        }
        if self.ema is not None:
            payload["ema"] = self.ema.state_dict()
        if self.standardizer is not None:
            payload["standardizer"] = self.standardizer.state_dict()
        atomic_torch_save(payload, path)

    def export_ema_weights(self, path: str) -> None:
        """Save standalone EMA-merged model weights for inference or warm-starting."""
        if not self.ctx.is_main or self.ema is None:
            return
        payload = {
            "step": self.step,
            "model": self.ema.merged_model_state_dict(self.raw_model),
            "config": self.exp_cfg.to_dict(),
            "standardizer": self.standardizer.state_dict() if self.standardizer else None,
        }
        atomic_torch_save(payload, path)

    def load_checkpoint(self, path: str, *, restore_optimizer: bool = True) -> dict[str, Any]:
        payload = torch.load(path, map_location="cpu")
        saved_cfg = payload.get("config", {})
        if saved_cfg:
            saved_rounds = saved_cfg.get("refine", {}).get("n_rounds")
            if saved_rounds is not None and int(saved_rounds) != self.refine_cfg.n_rounds:
                raise ValueError(
                    f"Checkpoint refine.n_rounds={saved_rounds} does not match "
                    f"current refine.n_rounds={self.refine_cfg.n_rounds}."
                )
        self.raw_model.load_state_dict(payload["model"])
        if restore_optimizer and "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if restore_optimizer and "scheduler" in payload:
            self.scheduler.load_state_dict(payload["scheduler"])
        if self.ema is not None and "ema" in payload:
            self.ema.load_state_dict(payload["ema"], device=self.device)
        if self.standardizer is None and payload.get("standardizer") is not None:
            self.standardizer = TargetStandardizer.from_state_dict(payload["standardizer"])
        self.step = int(payload.get("step", 0))
        self.best_metric = float(payload.get("best_metric", math.inf))
        return payload
