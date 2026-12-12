"""Conservative energy & atomic-force trainer on rMD17 (Track A & Track B).

Evaluates local geometric sensitivity of internal-coordinate-injected backbones
under the whitepaper §7.1 / §9 rMD17 benchmark protocol (E and F = -grad_pos E).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..config import ExperimentConfig
from ..constants import GAP_TARGET_INDEX, KCAL_TO_MEV, N_TARGETS
from ..data.dataset import collate_molecules, collate_plans
from ..data.rmd17 import RMD17Bundle, load_rmd17_npz
from ..geometry.ops import zero_center_pos
from ..models import build_track_model
from .dist import write_json
from .ema import EMA, build_linear_warmup_decay_scheduler


def _build_rmd17_batch(
    bundle: RMD17Bundle,
    frame_indices: np.ndarray,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Collate static topology + per-frame MD coordinates, energies, and forces."""
    feats = bundle.mol_feats
    n = int(feats.z.shape[0])
    m = int(feats.bond_pairs.shape[0])
    q = int(bundle.quad_atoms.shape[0])
    items: list[dict[str, Any]] = []
    plan_items: list[dict[str, Any]] = []

    for f_idx in frame_indices.tolist():
        items.append(
            {
                "index": int(f_idx),
                "n": n,
                "m": m,
                "z": feats.z,
                "atom_class": feats.atom_class,
                "atom_fields": feats.atom_fields,
                "pos": bundle.coords[int(f_idx)],
                "bond_pairs": feats.bond_pairs,
                "bond_fields": feats.bond_fields,
                "bond_class": feats.bond_class,
                "spd": feats.spd,
                "spd_line": feats.spd_line,
                "line_shared": feats.line_shared,
                "targets": np.zeros(N_TARGETS, dtype=np.float32),
            }
        )
        plan_items.append(
            {
                "n": n,
                "quad_atoms": bundle.quad_atoms,
                "quad_sub": np.zeros((q, n), dtype=bool),
                "quad_type": np.ones(q, dtype=np.int64),
                "quad_basin": np.zeros(q, dtype=np.int64),
                "quad_delta": np.zeros(q, dtype=np.float32),
                "quad_ring": np.zeros(q, dtype=np.int64),
                "quad_depth": np.ones(q, dtype=np.int64),
            }
        )

    mol_batch = collate_molecules(items)
    plan_batch = collate_plans(plan_items, n)
    energies = torch.from_numpy(bundle.energies[frame_indices].astype(np.float32))
    forces = torch.from_numpy(bundle.forces[frame_indices].astype(np.float32))
    return mol_batch, plan_batch, energies, forces


def _predict_energy_and_forces(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    plan: dict[str, torch.Tensor],
    *,
    e_mean: float,
    e_std: float,
    create_graph: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict molecular energy ``E`` and conservative atomic forces ``F = -dE/d(pos)``."""
    atom_mask = batch["atom_mask"].bool()
    pos = zero_center_pos(batch["pos"].float(), atom_mask).detach().requires_grad_(True)
    fwd_batch = {**batch, "pos": pos}
    out = model(
        fwd_batch,
        plan,
        n_rounds=0,
        gumbel_tau=0.0,
        final_mask_ratio=0.0,
        final_coord_noise=0.0,
        compute_r0=False,
    )
    e_norm = out.prop[:, GAP_TARGET_INDEX].float()
    e_pred = e_norm * float(e_std) + float(e_mean)
    grad_pos = torch.autograd.grad(
        e_pred.sum(),
        pos,
        create_graph=create_graph,
        retain_graph=create_graph,
    )[0]
    f_pred = -grad_pos * atom_mask.unsqueeze(-1).to(grad_pos.dtype)
    return e_pred, f_pred


def run_rmd17_benchmark(
    bundle: RMD17Bundle,
    exp_cfg: ExperimentConfig,
    *,
    device: str | torch.device = "cpu",
    w_energy: float = 0.05,
    w_force: float = 0.95,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Train and evaluate conservative Energy + Force model on ``bundle``."""
    log = log_fn or (lambda _msg: None)
    dev = torch.device(device)
    exp_cfg.refine.n_rounds = 0
    exp_cfg.refine.enabled = False

    model = build_track_model(exp_cfg, device=str(dev)).to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=exp_cfg.train.lr,
        weight_decay=exp_cfg.train.weight_decay,
        betas=exp_cfg.train.betas,
        eps=exp_cfg.train.eps,
    )
    scheduler = build_linear_warmup_decay_scheduler(optimizer, exp_cfg.train)
    ema = EMA(model, exp_cfg.train.ema_decay) if exp_cfg.train.ema_decay > 0 else None

    train_e = bundle.energies[bundle.train_idx]
    e_mean = float(train_e.mean())
    e_std = max(1e-6, float(train_e.std()))

    rng = np.random.default_rng(exp_cfg.train.seed)
    bs = max(1, int(exp_cfg.train.batch_size))
    total_steps = max(1, int(exp_cfg.train.total_steps))
    t0 = time.time()

    def _eval_indices(indices: np.ndarray) -> dict[str, float]:
        if ema is not None:
            ema.copy_to(model)
        e_err_sum = 0.0
        f_err_sum = 0.0
        n_mols = 0
        n_force_comp = 0
        try:
            model.eval()
            for start in range(0, len(indices), bs):
                sl = indices[start : start + bs]
                b_cpu, p_cpu, e_gt, f_gt = _build_rmd17_batch(bundle, sl)
                b_dev = {k: v.to(dev) for k, v in b_cpu.items()}
                p_dev = {k: v.to(dev) for k, v in p_cpu.items()}
                e_gt = e_gt.to(dev)
                f_gt = f_gt.to(dev)
                with torch.enable_grad():
                    e_pred, f_pred = _predict_energy_and_forces(
                        model, b_dev, p_dev, e_mean=e_mean, e_std=e_std, create_graph=False
                    )
                am = b_dev["atom_mask"].bool().unsqueeze(-1)
                e_err_sum += float((e_pred.detach() - e_gt).abs().sum().item())
                f_err_sum += float(((f_pred.detach() - f_gt).abs() * am).sum().item())
                n_mols += int(len(sl))
                n_force_comp += int(am.sum().item()) * 3
        finally:
            if ema is not None:
                ema.restore(model)
        e_kcal = e_err_sum / max(1, n_mols)
        f_kcal = f_err_sum / max(1, n_force_comp)
        return {
            "energy_mae_kcal": e_kcal,
            "force_mae_kcal_A": f_kcal,
            "energy_mae_mev": e_kcal * KCAL_TO_MEV,
            "force_mae_mev_A": f_kcal * KCAL_TO_MEV,
            "n": n_mols,
        }

    best_score = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    for step in range(1, total_steps + 1):
        model.train()
        replace_flag = len(bundle.train_idx) < bs
        chosen = rng.choice(bundle.train_idx, size=bs, replace=replace_flag)
        b_cpu, p_cpu, e_gt, f_gt = _build_rmd17_batch(bundle, chosen)
        b_dev = {k: v.to(dev) for k, v in b_cpu.items()}
        p_dev = {k: v.to(dev) for k, v in p_cpu.items()}
        e_gt = e_gt.to(dev)
        f_gt = f_gt.to(dev)

        e_pred, f_pred = _predict_energy_and_forces(
            model, b_dev, p_dev, e_mean=e_mean, e_std=e_std, create_graph=True
        )
        am = b_dev["atom_mask"].bool().unsqueeze(-1)
        l_e = (e_pred - e_gt).abs().mean()
        l_f = ((f_pred - f_gt).abs() * am).sum() / (am.sum().clamp_min(1) * 3.0)
        loss = float(w_energy) * l_e + float(w_force) * l_f

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if exp_cfg.train.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), exp_cfg.train.grad_clip)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(model)

        if step % max(1, exp_cfg.train.log_every) == 0:
            log(
                f"[rmd17:{bundle.molecule} step {step}] "
                f"e_mae={float(l_e):.4g} f_mae={float(l_f):.4g}"
            )
        if step % max(1, exp_cfg.train.eval_every) == 0 or step == total_steps:
            val_m = _eval_indices(bundle.val_idx)
            score = float(w_energy) * val_m["energy_mae_kcal"] + float(w_force) * val_m["force_mae_kcal_A"]
            if score < best_score:
                best_score = score
                src_sd = ema.merged_model_state_dict(model) if ema is not None else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        ema = None  # best_state already incorporates EMA weights

    val_metrics = _eval_indices(bundle.val_idx)
    test_metrics = _eval_indices(bundle.test_idx)
    elapsed_s = round(time.time() - t0, 3)

    os.makedirs(exp_cfg.train.out_dir, exist_ok=True)
    exp_cfg.save(os.path.join(exp_cfg.train.out_dir, "config.json"))
    payload = {
        "benchmark": "rmd17",
        "molecule": bundle.molecule,
        "split_id": bundle.split_id,
        "track": exp_cfg.train.track,
        "use_ic_feats": (
            exp_cfg.demol.bond_ic_feats
            if exp_cfg.train.track == "demol"
            else exp_cfg.goten.use_atom_ic_feats
        ),
        "steps": total_steps,
        "elapsed_s": elapsed_s,
        "val": val_metrics,
        "test": test_metrics,
    }
    write_json(os.path.join(exp_cfg.train.out_dir, "rmd17_metrics.json"), payload)
    log(
        f"[rmd17:{bundle.molecule} split-{bundle.split_id} test] "
        f"E_MAE={test_metrics['energy_mae_kcal']:.4f} kcal/mol ({test_metrics['energy_mae_mev']:.2f} meV) | "
        f"F_MAE={test_metrics['force_mae_kcal_A']:.4f} kcal/(mol*A) ({test_metrics['force_mae_mev_A']:.2f} meV/A)"
    )
    return payload


def run_rmd17_multi_split_benchmark(
    npz_path: str,
    exp_cfg: ExperimentConfig,
    *,
    molecule: str | None = None,
    split_ids: tuple[int, ...] = (1, 2, 3, 4, 5),
    device: str | torch.device = "cpu",
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute official GotenNet 5-split rMD17 evaluation and aggregate ``mean +- std``."""
    base_out = exp_cfg.train.out_dir
    per_split: list[dict[str, Any]] = []
    for sp_id in split_ids:
        bundle = load_rmd17_npz(
            npz_path,
            molecule=molecule,
            split_id=int(sp_id),
            seed=exp_cfg.train.seed,
        )
        sp_cfg = ExperimentConfig.from_dict(exp_cfg.to_dict())
        sp_cfg.train.out_dir = (
            base_out if len(split_ids) == 1 else os.path.join(base_out, f"split_{int(sp_id)}")
        )
        res = run_rmd17_benchmark(bundle, sp_cfg, device=device, log_fn=log_fn)
        per_split.append(res)

    if len(per_split) == 1:
        return per_split[0]

    e_kcals = [float(r["test"]["energy_mae_kcal"]) for r in per_split]
    f_kcals = [float(r["test"]["force_mae_kcal_A"]) for r in per_split]
    e_mevs = [float(r["test"]["energy_mae_mev"]) for r in per_split]
    f_mevs = [float(r["test"]["force_mae_mev_A"]) for r in per_split]

    agg = {
        "benchmark": "rmd17",
        "molecule": per_split[0]["molecule"],
        "split_id": "1..5_mean" if len(split_ids) == 5 else ",".join(str(s) for s in split_ids),
        "n_splits": len(per_split),
        "track": exp_cfg.train.track,
        "use_ic_feats": per_split[0]["use_ic_feats"],
        "steps": exp_cfg.train.total_steps,
        "test": {
            "energy_mae_kcal": float(np.mean(e_kcals)),
            "energy_std_kcal": float(np.std(e_kcals, ddof=1)),
            "force_mae_kcal_A": float(np.mean(f_kcals)),
            "force_std_kcal_A": float(np.std(f_kcals, ddof=1)),
            "energy_mae_mev": float(np.mean(e_mevs)),
            "energy_std_mev": float(np.std(e_mevs, ddof=1)),
            "force_mae_mev_A": float(np.mean(f_mevs)),
            "force_std_mev_A": float(np.std(f_mevs, ddof=1)),
        },
        "splits_detail": per_split,
    }
    os.makedirs(base_out, exist_ok=True)
    exp_cfg.save(os.path.join(base_out, "config.json"))
    write_json(os.path.join(base_out, "rmd17_metrics.json"), agg)
    return agg
