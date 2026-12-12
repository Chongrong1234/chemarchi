"""Unified DDP-ready closed-loop trainer for Track A (DeMol) and Track B (GotenNet)."""

from __future__ import annotations

import contextlib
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
from ..constants import (
    EV_TO_MEV,
    PLANE_TYPE_IDS,
    PLANE_TYPE_NAMES,
    QM9_ENERGETIC_TARGETS,
    TARGET_NAMES,
    TARGET_UNITS,
)
from ..data.dataset import DistributedEvalSampler
from ..geometry.head import active_plane_unit_mask
from ..geometry.ops import (
    bond_length_drift_sums,
    clash_loss,
    clash_violation_stats,
    zero_center_pos,
)
from ..geometry.surgery import sample_torsion_conformer_batch
from .dist import DistContext, all_reduce_sum, atomic_torch_save, dist_barrier, set_seed, write_json
from .ema import EMA, build_linear_warmup_decay_scheduler
from .losses import (
    MultiTaskLoss,
    TargetStandardizer,
    compute_geometry_supervision_loss,
    compute_plane_geom_basin_hits,
    compute_plane_tau_error_sums,
)

# Canonical ordered keys for fixed-shape cross-rank training log reduction
_TRAIN_REDUCE_KEYS: tuple[str, ...] = (
    "loss",
    "task_total",
    "prop",
    "mask",
    "coord",
    "bond",
    "r0_prop",
    "clash",
    "geom",
    "mag_l1",
    "dir_ce_conj",
    "dir_ce_spsp",
    "dir_ce_sp2sp3",
    "dir_ce_ring",
    "dtau_deg",
    "dir_conf",
    "tau_err_deg_all",
    "tau_err_deg_conj",
    "tau_err_deg_spsp",
    "tau_err_deg_sp2sp3",
    "tau_err_deg_ring",
)

_EVAL_TAU_KEYS: tuple[str, ...] = (
    "all",
    *(PLANE_TYPE_NAMES[tid] for tid in PLANE_TYPE_IDS),
)


class ClosedLoopTrainer:
    """Production DDP-parallel closed-loop trainer for ``DeMolTrack`` and ``GotenTrack``."""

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
                backend="none",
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
            # DDP constructor has already broadcast rank-0 initial weights to all ranks;
            # now offset per-rank runtime PRNG so stochastic masks, coord noise, and
            # Gumbel noise are statistically independent across ranks.
            set_seed(self.cfg.seed + self.ctx.rank)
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
        self.best_step = 0
        self.best_metric = math.inf
        if self.ctx.is_main:
            os.makedirs(self.cfg.out_dir, exist_ok=True)
        dist_barrier(self.ctx)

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
        """Run one forward + backward micro-batch step (using ``no_sync`` on intermediate steps)."""
        self.model.train()
        batch = self.to_device(batch)
        plan = batch.pop("plan")

        atom_mask = batch["atom_mask"].bool()
        batch["pos"] = zero_center_pos(batch["pos"].float(), atom_mask)
        batch["targets"] = self.normalize_targets(batch["targets"].double()).float()

        use_r0 = self.loss_cfg.r0_calib_w > 0.0 and self.refine_cfg.n_rounds > 0
        gumbel_tau = self.current_gumbel_tau()
        w_geom = self.current_geom_weight()

        # Suppress redundant DDP gradient all-reduce on intermediate accumulation micro-batches
        sync_ctx = (
            self.model.no_sync()  # type: ignore[operator]
            if (self.ctx.ddp and not do_update and hasattr(self.model, "no_sync"))
            else contextlib.nullcontext()
        )

        with sync_ctx:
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
                    l_geom, geom_parts = compute_geometry_supervision_loss(
                        out,
                        plan,
                        active_plane_types=self.refine_cfg.active_plane_types,
                        use_stay_slot=self.refine_cfg.use_stay_slot,
                        pos_init=batch["pos"],
                        bond_idx=batch["bond_idx"],
                        bond_mask=batch["bond_mask"],
                    )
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

    def _reduce_train_parts(self, window_sums: dict[str, list[float]], last_parts: dict[str, float]) -> dict[str, float]:
        """Average training log scalars across accumulation window and all DDP ranks."""
        local_avg = {k: v[0] / max(1.0, v[1]) for k, v in window_sums.items()}
        if not self.ctx.ddp:
            out = dict(local_avg)
            for k in ("w_geom", "lr"):
                if k in last_parts:
                    out[k] = last_parts[k]
            return out

        # Pack fixed-shape (K, 2) [value, present_flag] tensor so ranks with missing
        # plane types (e.g. a batch without rings) never cause all_reduce shape mismatches.
        buf = torch.zeros((len(_TRAIN_REDUCE_KEYS), 2), dtype=torch.float64, device=self.device)
        for idx, key in enumerate(_TRAIN_REDUCE_KEYS):
            if key in local_avg:
                buf[idx, 0] = float(local_avg[key])
                buf[idx, 1] = 1.0
        all_reduce_sum(buf, self.ctx)

        reduced: dict[str, float] = {}
        buf_cpu = buf.cpu().tolist()
        for idx, key in enumerate(_TRAIN_REDUCE_KEYS):
            val_sum, cnt = buf_cpu[idx]
            if cnt > 0:
                reduced[key] = val_sum / cnt
        for k in ("w_geom", "lr"):
            if k in last_parts:
                reduced[k] = last_parts[k]
        return reduced

    @torch.no_grad()
    def evaluate(
        self,
        loader: Iterable[dict[str, Any]],
        *,
        use_ema: bool = True,
        n_rounds_override: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate property MAE (meV), r=0 MAE, Gate-4 basin accuracy, clash rate, and dihedral errors.

        When ``loader`` uses ``DistributedEvalSampler`` under DDP, each rank evaluates
        its disjoint ``1 / world_size`` shard and a single ``all_reduce(SUM)`` over
        sufficient statistics produces exact global metrics on all ranks.
        """
        t_eval0 = time.time()
        swap_ema = use_ema and self.ema is not None
        if swap_ema:
            assert self.ema is not None
            self.ema.copy_to(self.raw_model)

        rounds = self.refine_cfg.n_rounds if n_rounds_override is None else n_rounds_override
        if not getattr(self.raw_model, "has_refine", False):
            rounds = 0

        ti = list(self.loss_cfg.target_indices)
        n_sel = len(ti)
        compute_r0 = rounds > 0

        loss_sum = 0.0
        loss_n = 0
        coord_sq = 0.0
        coord_n = 0
        dtau_sum = [0.0] * rounds
        dtau_cnt = 0
        conf_sum = 0.0
        conf_cnt = 0
        stay_sum = 0.0
        stay_cnt = 0
        geom_basin_hits = 0.0
        geom_basin_cnt = 0
        clash_hinge_sum = 0.0
        clash_pairs = 0
        clash_total_pairs = 0
        clash_mols = 0
        bond_drift_sum = 0.0
        bond_cnt = 0
        tau_err_acc: dict[str, list[float]] = {k: [0.0, 0.0] for k in _EVAL_TAU_KEYS}
        basin_acc_acc: dict[str, list[float]] = {k: [0.0, 0.0] for k in _EVAL_TAU_KEYS}
        abs_err_sum = [0.0] * n_sel
        abs_err_cnt = [0.0] * n_sel
        r0_err_sum = [0.0] * n_sel
        r0_err_cnt = [0.0] * n_sel

        try:
            self.raw_model.eval()
            for batch in loader:
                batch = self.to_device(batch)
                plan = batch.pop("plan")
                atom_mask = batch["atom_mask"].bool()
                batch["pos"] = zero_center_pos(batch["pos"].float(), atom_mask)

                raw_targets = batch["targets"].double()
                norm_targets = self.normalize_targets(raw_targets).float()
                eval_batch = {**batch, "targets": norm_targets}

                out = self.raw_model(
                    eval_batch,
                    plan,
                    n_rounds=rounds,
                    gumbel_tau=0.0,
                    final_mask_ratio=0.0,
                    final_coord_noise=0.0,
                    compute_r0=compute_r0,
                    r0_detach_backbone=True,
                )

                loss, _ = self.criterion(out, eval_batch)
                b_size = int(raw_targets.shape[0])
                loss_sum += float(loss) * b_size
                loss_n += b_size

                qm = plan["quad_mask"].bool()
                ptype = plan["quad_type"].long()
                active_qm = active_plane_unit_mask(qm, ptype, self.refine_cfg.active_plane_types)
                q_active = int(active_qm.sum())
                for r_idx, dr in enumerate(out.dtau_rounds):
                    dtau_sum[r_idx] += float(dr[active_qm].abs().sum())
                dtau_cnt += q_active

                if out.head_rounds:
                    last_h = out.head_rounds[-1]
                    if "refine_conf" in last_h and q_active > 0:
                        conf_sum += float(last_h["refine_conf"][active_qm].sum())
                        conf_cnt += q_active
                    if "refine_cls" in last_h and q_active > 0:
                        stay_sum += float((last_h["refine_cls"][active_qm] == 0).sum().item())
                        stay_cnt += q_active
                    if "refine_basin_pred" in last_h:
                        true_basin = plan["quad_basin"].long()
                        labeled_m = active_qm & (true_basin > 0)
                        if bool(labeled_m.any()):
                            correct = (last_h["refine_basin_pred"].long() == true_basin) & labeled_m
                            basin_acc_acc["all"][0] += float(correct.sum().item())
                            basin_acc_acc["all"][1] += float(labeled_m.sum().item())
                            for tid in PLANE_TYPE_IDS:
                                mt = labeled_m & (ptype == tid)
                                m_cnt = int(mt.sum().item())
                                if m_cnt > 0:
                                    tname = PLANE_TYPE_NAMES[tid]
                                    basin_acc_acc[tname][0] += float((correct & mt).sum().item())
                                    basin_acc_acc[tname][1] += float(m_cnt)

                err_sums = compute_plane_tau_error_sums(out.pos_final, plan)
                for ptype_name, (esum, ecnt) in err_sums.items():
                    if ptype_name in tau_err_acc:
                        tau_err_acc[ptype_name][0] += esum
                        tau_err_acc[ptype_name][1] += ecnt

                g_hits, g_cnt = compute_plane_geom_basin_hits(out.pos_final, plan)
                geom_basin_hits += g_hits
                geom_basin_cnt += g_cnt

                c_hinge, c_pairs, c_tot, c_mols = clash_violation_stats(
                    out.pos_final,
                    batch["atom_class"],
                    atom_mask,
                    batch["spd"],
                    d_min=self.loss_cfg.clash_dmin,
                )
                clash_hinge_sum += c_hinge
                clash_pairs += c_pairs
                clash_total_pairs += c_tot
                clash_mols += c_mols

                b_drift, b_cnt = bond_length_drift_sums(
                    out.pos_final, batch["pos"], batch["bond_idx"], batch["bond_mask"]
                )
                bond_drift_sum += b_drift
                bond_cnt += b_cnt

                pred = out.prop.double()
                if self.standardizer is not None:
                    pred = self.standardizer.denormalize(pred)  # type: ignore[assignment]

                cols = torch.as_tensor(ti, device=pred.device, dtype=torch.long)
                pred_sel = pred.index_select(-1, cols)
                gt_sel = raw_targets.index_select(-1, cols)
                finite = torch.isfinite(gt_sel)
                diff = torch.where(finite, (pred_sel - gt_sel).abs(), torch.zeros_like(pred_sel))
                per_sum = diff.double().sum(dim=0).cpu().tolist()
                per_cnt = finite.double().sum(dim=0).cpu().tolist()
                for k_i in range(n_sel):
                    abs_err_sum[k_i] += per_sum[k_i]
                    abs_err_cnt[k_i] += per_cnt[k_i]

                if out.r0_prop is not None:
                    p0 = out.r0_prop.double()
                    if self.standardizer is not None:
                        p0 = self.standardizer.denormalize(p0)  # type: ignore[assignment]
                    p0_sel = p0.index_select(-1, cols)
                    r0_diff = torch.where(finite, (p0_sel - gt_sel).abs(), torch.zeros_like(p0_sel))
                    r0_ps = r0_diff.double().sum(dim=0).cpu().tolist()
                    for k_i in range(n_sel):
                        r0_err_sum[k_i] += r0_ps[k_i]
                        r0_err_cnt[k_i] += per_cnt[k_i]

                if "coord_pred" in out.aux and "coord_target" in out.aux:
                    sq = (out.aux["coord_pred"] - out.aux["coord_target"]).square().sum(dim=-1)
                    coord_sq += float((sq * atom_mask).sum())
                    coord_n += int(atom_mask.sum())
        finally:
            if swap_ema:
                assert self.ema is not None
                self.ema.restore(self.raw_model)

        is_sharded = isinstance(getattr(loader, "sampler", None), DistributedEvalSampler)
        if self.ctx.ddp and is_sharded:
            packed: list[float] = [
                loss_sum,
                float(loss_n),
                coord_sq,
                float(coord_n),
                *dtau_sum,
                float(dtau_cnt),
                conf_sum,
                float(conf_cnt),
                stay_sum,
                float(stay_cnt),
                geom_basin_hits,
                float(geom_basin_cnt),
                clash_hinge_sum,
                float(clash_pairs),
                float(clash_total_pairs),
                float(clash_mols),
                bond_drift_sum,
                float(bond_cnt),
            ]
            for key in _EVAL_TAU_KEYS:
                packed.extend(tau_err_acc[key])
            for key in _EVAL_TAU_KEYS:
                packed.extend(basin_acc_acc[key])
            packed.extend(abs_err_sum)
            packed.extend(abs_err_cnt)
            packed.extend(r0_err_sum)
            packed.extend(r0_err_cnt)

            vec = torch.tensor(packed, dtype=torch.float64, device=self.device)
            all_reduce_sum(vec, self.ctx)
            unpacked = vec.cpu().tolist()

            pos_i = 0
            loss_sum = unpacked[pos_i]
            loss_n = int(round(unpacked[pos_i + 1]))
            coord_sq = unpacked[pos_i + 2]
            coord_n = int(round(unpacked[pos_i + 3]))
            pos_i += 4

            dtau_sum = unpacked[pos_i : pos_i + rounds]
            pos_i += rounds
            dtau_cnt = int(round(unpacked[pos_i]))
            conf_sum = unpacked[pos_i + 1]
            conf_cnt = int(round(unpacked[pos_i + 2]))
            pos_i += 3

            stay_sum = unpacked[pos_i]
            stay_cnt = int(round(unpacked[pos_i + 1]))
            geom_basin_hits = unpacked[pos_i + 2]
            geom_basin_cnt = int(round(unpacked[pos_i + 3]))
            pos_i += 4

            clash_hinge_sum = unpacked[pos_i]
            clash_pairs = int(round(unpacked[pos_i + 1]))
            clash_total_pairs = int(round(unpacked[pos_i + 2]))
            clash_mols = int(round(unpacked[pos_i + 3]))
            bond_drift_sum = unpacked[pos_i + 4]
            bond_cnt = int(round(unpacked[pos_i + 5]))
            pos_i += 6

            for key in _EVAL_TAU_KEYS:
                tau_err_acc[key] = [unpacked[pos_i], unpacked[pos_i + 1]]
                pos_i += 2
            for key in _EVAL_TAU_KEYS:
                basin_acc_acc[key] = [unpacked[pos_i], unpacked[pos_i + 1]]
                pos_i += 2

            abs_err_sum = unpacked[pos_i : pos_i + n_sel]
            pos_i += n_sel
            abs_err_cnt = unpacked[pos_i : pos_i + n_sel]
            pos_i += n_sel
            r0_err_sum = unpacked[pos_i : pos_i + n_sel]
            pos_i += n_sel
            r0_err_cnt = unpacked[pos_i : pos_i + n_sel]
            pos_i += n_sel
            assert pos_i == len(unpacked), f"DDP eval unpack mismatch ({pos_i} != {len(unpacked)})"

        mae_vec = [
            (abs_err_sum[i] / abs_err_cnt[i]) if abs_err_cnt[i] > 0 else 0.0
            for i in range(n_sel)
        ]
        r0_mae_dict: dict[str, float] | None = None
        if compute_r0 and any(c > 0 for c in r0_err_cnt):
            r0_mae_dict = {
                name: ((r0_err_sum[i] / r0_err_cnt[i]) if r0_err_cnt[i] > 0 else 0.0)
                for i, name in enumerate(self.target_names)
            }

        tau_err_by_type = {
            k: float(v[0] / v[1]) for k, v in tau_err_acc.items() if v[1] > 0
        }
        basin_acc_by_type = {
            k: float(v[0] / v[1]) for k, v in basin_acc_acc.items() if v[1] > 0
        }
        eval_elapsed_s = max(1e-6, time.time() - t_eval0)

        mae_dict = {name: float(mae_vec[i]) for i, name in enumerate(self.target_names)}
        mae_ev_dict = {
            name: float(val / EV_TO_MEV)
            for name, val in mae_dict.items()
            if name in QM9_ENERGETIC_TARGETS
        }
        return {
            "loss": loss_sum / max(1, loss_n),
            "mae": mae_dict,
            "mae_ev": mae_ev_dict,
            "target_units": {name: TARGET_UNITS.get(name, "meV") for name in self.target_names},
            "r0_mae": r0_mae_dict,
            "mae_vector": mae_vec,
            "coord_rmse": math.sqrt(coord_sq / max(1, coord_n)) if coord_n > 0 else 0.0,
            "dtau_deg_per_round": [
                math.degrees(s / max(1, dtau_cnt)) for s in dtau_sum
            ],
            "dir_conf": (conf_sum / conf_cnt) if conf_cnt > 0 else 0.0,
            "stay_rate": (stay_sum / stay_cnt) if stay_cnt > 0 else None,
            "basin_acc": basin_acc_by_type.get("all"),
            "basin_acc_by_type": basin_acc_by_type,
            "geom_basin_acc": (geom_basin_hits / geom_basin_cnt) if geom_basin_cnt > 0 else None,
            "clash_hinge": (clash_hinge_sum / clash_total_pairs) if clash_total_pairs > 0 else 0.0,
            "clash_pair_rate": (clash_pairs / clash_total_pairs) if clash_total_pairs > 0 else 0.0,
            "clash_mol_rate": (clash_mols / loss_n) if loss_n > 0 else 0.0,
            "bond_len_drift_A": (bond_drift_sum / bond_cnt) if bond_cnt > 0 else 0.0,
            "eval_elapsed_s": round(eval_elapsed_s, 4),
            "mol_per_sec": round(loss_n / eval_elapsed_s, 2) if loss_n > 0 else 0.0,
            "tau_err_deg_by_type": tau_err_by_type,
            "n": loss_n,
        }

    @torch.no_grad()
    def evaluate_conformer_ensemble(
        self,
        loader: Iterable[dict[str, Any]],
        *,
        ensemble_k: int = 4,
        seed: int = 42,
        jitter_deg: float = 8.0,
        use_ema: bool = True,
    ) -> dict[str, Any]:
        """Equal-compute test-time K-conformer ensemble evaluation for R=0 baseline comparison.

        Averages property predictions over ``ensemble_k`` forward passes per molecule
        (conformer 0 = input RDKit best-of-16 conformer; conformers 1..K-1 = independent
        isometric torsion-basin conformers). For ``K = R + 1`` (e.g. ``K = 4`` vs ``R = 3``),
        this matches the exact backbone forward-pass budget of closed-loop refinement.
        """
        if ensemble_k < 1:
            raise ValueError(f"ensemble_k must be >= 1, got {ensemble_k}")
        if ensemble_k == 1:
            return self.evaluate(loader, use_ema=use_ema, n_rounds_override=0)

        t0 = time.time()
        swap_ema = use_ema and self.ema is not None
        if swap_ema:
            assert self.ema is not None
            self.ema.copy_to(self.raw_model)

        ti = list(self.loss_cfg.target_indices)
        n_sel = len(ti)
        abs_err_sum = [0.0] * n_sel
        abs_err_cnt = [0.0] * n_sel
        r0_single_sum = [0.0] * n_sel
        loss_n = 0

        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed) + int(self.ctx.rank) * 10_007)

        try:
            self.raw_model.eval()
            for batch in loader:
                batch = self.to_device(batch)
                plan = batch.pop("plan")
                atom_mask = batch["atom_mask"].bool()
                pos0 = zero_center_pos(batch["pos"].float(), atom_mask)
                raw_targets = batch["targets"].double()
                norm_targets = self.normalize_targets(raw_targets).float()

                pred_acc: torch.Tensor | None = None
                single_pred: torch.Tensor | None = None
                for k_idx in range(ensemble_k):
                    if k_idx == 0:
                        pos_k = pos0
                    else:
                        pos_k = sample_torsion_conformer_batch(
                            pos0, plan, atom_mask, generator=gen, jitter_deg=jitter_deg
                        )
                        pos_k = zero_center_pos(pos_k, atom_mask)
                    eval_batch = {**batch, "pos": pos_k, "targets": norm_targets}
                    out = self.raw_model(
                        eval_batch,
                        plan,
                        n_rounds=0,
                        gumbel_tau=0.0,
                        final_mask_ratio=0.0,
                        final_coord_noise=0.0,
                        compute_r0=False,
                    )
                    p_k = out.prop.double()
                    if self.standardizer is not None:
                        p_k = self.standardizer.denormalize(p_k)  # type: ignore[assignment]
                    if k_idx == 0:
                        single_pred = p_k
                    pred_acc = p_k if pred_acc is None else (pred_acc + p_k)

                assert pred_acc is not None and single_pred is not None
                pred_ens = pred_acc / float(ensemble_k)

                cols = torch.as_tensor(ti, device=pred_ens.device, dtype=torch.long)
                gt_sel = raw_targets.index_select(-1, cols)
                finite = torch.isfinite(gt_sel)

                ens_sel = pred_ens.index_select(-1, cols)
                diff_ens = torch.where(finite, (ens_sel - gt_sel).abs(), torch.zeros_like(ens_sel))
                s_sel = single_pred.index_select(-1, cols)
                diff_s = torch.where(finite, (s_sel - gt_sel).abs(), torch.zeros_like(s_sel))

                per_ens = diff_ens.double().sum(dim=0).cpu().tolist()
                per_s = diff_s.double().sum(dim=0).cpu().tolist()
                per_cnt = finite.double().sum(dim=0).cpu().tolist()
                for i in range(n_sel):
                    abs_err_sum[i] += per_ens[i]
                    r0_single_sum[i] += per_s[i]
                    abs_err_cnt[i] += per_cnt[i]
                loss_n += int(raw_targets.shape[0])
        finally:
            if swap_ema:
                assert self.ema is not None
                self.ema.restore(self.raw_model)

        is_sharded = isinstance(getattr(loader, "sampler", None), DistributedEvalSampler)
        if self.ctx.ddp and is_sharded:
            vec = torch.tensor(
                [float(loss_n), *abs_err_sum, *r0_single_sum, *abs_err_cnt],
                dtype=torch.float64,
                device=self.device,
            )
            all_reduce_sum(vec, self.ctx)
            unp = vec.cpu().tolist()
            loss_n = int(round(unp[0]))
            abs_err_sum = unp[1 : 1 + n_sel]
            r0_single_sum = unp[1 + n_sel : 1 + 2 * n_sel]
            abs_err_cnt = unp[1 + 2 * n_sel : 1 + 3 * n_sel]

        mae_vec = [
            (abs_err_sum[i] / abs_err_cnt[i]) if abs_err_cnt[i] > 0 else 0.0
            for i in range(n_sel)
        ]
        r0_dict = {
            name: ((r0_single_sum[i] / abs_err_cnt[i]) if abs_err_cnt[i] > 0 else 0.0)
            for i, name in enumerate(self.target_names)
        }
        mae_dict = {name: float(mae_vec[i]) for i, name in enumerate(self.target_names)}
        mae_ev_dict = {
            name: float(val / EV_TO_MEV)
            for name, val in mae_dict.items()
            if name in QM9_ENERGETIC_TARGETS
        }
        elapsed = max(1e-6, time.time() - t0)
        return {
            "loss": 0.0,
            "mae": mae_dict,
            "mae_ev": mae_ev_dict,
            "target_units": {name: TARGET_UNITS.get(name, "meV") for name in self.target_names},
            "r0_mae": r0_dict,
            "mae_vector": mae_vec,
            "ensemble_k": ensemble_k,
            "dtau_deg_per_round": [],
            "dir_conf": 0.0,
            "stay_rate": None,
            "basin_acc": None,
            "basin_acc_by_type": {},
            "geom_basin_acc": None,
            "clash_hinge": 0.0,
            "clash_pair_rate": 0.0,
            "clash_mol_rate": 0.0,
            "bond_len_drift_A": 0.0,
            "eval_elapsed_s": round(elapsed, 4),
            "mol_per_sec": round(loss_n / elapsed, 2) if loss_n > 0 else 0.0,
            "tau_err_deg_by_type": {},
            "n": loss_n,
        }

    @torch.no_grad()
    def predict_ordered(
        self,
        loader: Any,
        *,
        target_name: str = "gap",
        use_ema: bool = True,
        n_rounds_override: int | None = None,
        output_unit: str = "ev",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict ordered 1D ``(mol_indices, y_pred)`` across single-GPU or DDP shards.

        When ``output_unit == 'ev'``, energetic targets stored internally in ``meV``
        are divided by ``1000.0`` so ``np.savez_compressed(path, y_pred=y_pred)`` is
        directly compatible with ``ogb.lsc.PCQM4Mv2Evaluator``.
        """
        col_idx = TARGET_NAMES.index(target_name)
        swap_ema = use_ema and self.ema is not None
        if swap_ema:
            assert self.ema is not None
            self.ema.copy_to(self.raw_model)

        rounds = self.refine_cfg.n_rounds if n_rounds_override is None else n_rounds_override
        if not getattr(self.raw_model, "has_refine", False):
            rounds = 0

        local_ids: list[np.ndarray] = []
        local_preds: list[np.ndarray] = []
        try:
            self.raw_model.eval()
            for batch in loader:
                batch = self.to_device(batch)
                plan = batch.pop("plan")
                atom_mask = batch["atom_mask"].bool()
                batch["pos"] = zero_center_pos(batch["pos"].float(), atom_mask)
                out = self.raw_model(
                    batch,
                    plan,
                    n_rounds=rounds,
                    gumbel_tau=0.0,
                    final_mask_ratio=0.0,
                    final_coord_noise=0.0,
                    compute_r0=False,
                )
                pred = out.prop.double()
                if self.standardizer is not None:
                    pred = self.standardizer.denormalize(pred)  # type: ignore[assignment]
                vals = pred[:, col_idx].double().cpu().numpy()
                if output_unit == "ev" and target_name in QM9_ENERGETIC_TARGETS:
                    vals = vals / EV_TO_MEV
                local_preds.append(vals)
                local_ids.append(batch["index"].long().cpu().numpy())
        finally:
            if swap_ema:
                assert self.ema is not None
                self.ema.restore(self.raw_model)

        ids_cat = np.concatenate(local_ids) if local_ids else np.zeros(0, dtype=np.int64)
        preds_cat = np.concatenate(local_preds) if local_preds else np.zeros(0, dtype=np.float64)

        sampler = getattr(loader, "sampler", None)
        if self.ctx.ddp and isinstance(sampler, DistributedEvalSampler):
            total_n = int(sampler.dataset_len)
            buf = torch.zeros((total_n, 2), dtype=torch.float64, device=self.device)
            positions = list(range(self.ctx.rank, total_n, self.ctx.world_size))
            if positions:
                pos_t = torch.tensor(positions, dtype=torch.long, device=self.device)
                buf[pos_t, 0] = torch.from_numpy(ids_cat.astype(np.float64)).to(self.device)
                buf[pos_t, 1] = torch.from_numpy(preds_cat).to(self.device)
            all_reduce_sum(buf, self.ctx)
            buf_np = buf.cpu().numpy()
            return np.round(buf_np[:, 0]).astype(np.int64), buf_np[:, 1].astype(np.float32)

        return ids_cat.astype(np.int64), preds_cat.astype(np.float32)

    def fit(
        self,
        train_loader: Iterable[dict[str, Any]],
        val_loader: Iterable[dict[str, Any]] | None = None,
        *,
        log_fn: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Step-driven DDP training loop with sharded evaluation, EMA, and checkpointing."""
        log = log_fn if (log_fn is not None and self.ctx.is_main) else (lambda _msg: None)
        history: list[dict[str, Any]] = []
        t0 = time.time()
        accum = max(1, int(self.cfg.accum_steps))
        eff_global_batch = self.cfg.batch_size * accum * self.ctx.world_size
        log(
            f"[train] batch/gpu={self.cfg.batch_size} accum={accum} "
            f"world_size={self.ctx.world_size} -> global_batch={eff_global_batch}"
        )

        no_improve = 0
        micro = 0
        window_sums: dict[str, list[float]] = {}

        for batch in train_loader:
            if self.step >= self.cfg.total_steps:
                break
            micro += 1
            do_update = (micro % accum) == 0
            parts = self.train_step(batch, accum_scale=1.0 / accum, do_update=do_update)
            for k, v in parts.items():
                if k not in ("w_geom", "lr"):
                    slot = window_sums.setdefault(k, [0.0, 0.0])
                    slot[0] += float(v)
                    slot[1] += 1.0

            if not do_update:
                continue

            if self.step % self.cfg.log_every == 0:
                reduced_parts = self._reduce_train_parts(window_sums, parts)
                kv_str = " ".join(f"{k}={v:.5g}" for k, v in reduced_parts.items())
                log(f"[step {self.step}] {kv_str}")
            window_sums.clear()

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
                log(
                    f"[val {self.step}] n={metrics['n']} loss={metrics['loss']:.5g} "
                    f"{mae_str}{r0_str} {tau_str}"
                )
                if self.ctx.is_main:
                    write_json(
                        os.path.join(self.cfg.out_dir, "progress_metrics.json"),
                        {
                            "steps": self.step,
                            "status": "in_progress",
                            "input_geom": self.cfg.effective_eval_input_geom,
                            "train_input_geom": self.cfg.input_geom,
                            "eval_input_geom": self.cfg.effective_eval_input_geom,
                            "splits": {"val": metrics},
                        },
                    )

                primary_score = next(iter(metrics["mae"].values()), metrics["loss"])
                if hasattr(self.scheduler, "step_metric"):
                    self.scheduler.step_metric(float(primary_score))
                improved = primary_score < self.best_metric
                if improved:
                    self.best_metric = primary_score
                    self.best_step = self.step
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
        dist_barrier(self.ctx)
        elapsed_s = max(1e-6, time.time() - t0)
        elapsed_min = elapsed_s / 60.0
        log(f"[train] finished {self.step} steps in {elapsed_min:.2f} min (best_step={self.best_step})")
        return {
            "steps": self.step,
            "best_step": self.best_step,
            "best_metric": self.best_metric,
            "elapsed_s": round(elapsed_s, 3),
            "steps_per_sec": round(self.step / elapsed_s, 3),
            "history": history,
        }

    def save_checkpoint(self, path: str, metrics: dict[str, Any] | None = None) -> None:
        if not self.ctx.is_main:
            return
        payload: dict[str, Any] = {
            "step": self.step,
            "best_step": self.best_step,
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
        self.best_step = int(payload.get("best_step", self.step))
        self.best_metric = float(payload.get("best_metric", math.inf))
        # Synchronize all ranks before training starts so rank 0 cannot overwrite
        # `last.pt` while slower ranks are still reading it from shared storage.
        dist_barrier(self.ctx)
        return payload
