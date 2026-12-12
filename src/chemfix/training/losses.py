"""Target standardization, multi-task objectives, and closed-loop geometry supervision."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import LossConfig
from ..constants import (
    MAX_BASIN_CLASSES,
    PLANE_TYPE_IDS,
    PLANE_TYPE_NAMES,
)
from ..geometry.head import (
    active_plane_unit_mask,
    default_centers,
    masked_basin_ce,
    masked_basin_hurdle_l1,
    valid_class_mask,
)
from ..geometry.ops import batch_torsion_cossin, safe_norm
from ..models.protocol import ClosedLoopOutput


class TargetStandardizer:
    """NaN-safe per-target mean/std normalizer fitted on training targets."""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.maximum(np.asarray(std, dtype=np.float64), 1e-8)

    @classmethod
    def fit(cls, targets: np.ndarray) -> TargetStandardizer:
        arr = np.asarray(targets, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(arr, axis=0)
            std = np.nanstd(arr, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
        return cls(mean, std)

    def normalize(self, x: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if torch.is_tensor(x):
            mean = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
            std = torch.as_tensor(self.std, dtype=x.dtype, device=x.device)
            return (x - mean) / std
        return ((np.asarray(x, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def denormalize(self, x: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if torch.is_tensor(x):
            mean = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
            std = torch.as_tensor(self.std, dtype=x.dtype, device=x.device)
            return x * std + mean
        return (np.asarray(x, dtype=np.float64) * self.std + self.mean).astype(np.float64)

    def state_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> TargetStandardizer:
        return cls(np.asarray(state["mean"]), np.asarray(state["std"]))

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.state_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> TargetStandardizer:
        with open(path, encoding="utf-8") as fh:
            return cls.from_state_dict(json.load(fh))


class MultiTaskLoss(nn.Module):
    """Unified property + optional DeMol auxiliary (mask/coord/bond) objective."""

    def __init__(self, cfg: LossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LossConfig()

    def property_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        idx = torch.as_tensor(cfg.target_indices, device=pred.device, dtype=torch.long)
        p = pred.index_select(-1, idx)
        t = target.index_select(-1, idx)
        weights = torch.as_tensor(cfg.target_weights, dtype=p.dtype, device=p.device)

        finite = torch.isfinite(t)
        diff = (p - t).abs() if cfg.prop_mode == "mae" else (p - t).square()
        diff = torch.where(finite, diff, torch.zeros_like(diff))
        denom = finite.to(p.dtype).sum(dim=0).clamp_min(1.0)
        per_col = diff.sum(dim=0) / denom
        return (per_col * weights).sum() / weights.sum().clamp_min(1e-8)

    def mask_loss(
        self,
        atom_logits: torch.Tensor,
        atom_class: torch.Tensor,
        masked_atoms: torch.Tensor,
        mask_token: torch.Tensor | None = None,
    ) -> torch.Tensor:
        anchor = atom_logits.sum() * 0.0
        if mask_token is not None:
            anchor = anchor + mask_token.sum() * 0.0
        if not bool(masked_atoms.any()):
            return anchor
        return F.cross_entropy(atom_logits[masked_atoms], atom_class[masked_atoms]) + anchor

    def coord_loss(
        self,
        coord_pred: torch.Tensor,
        coord_target: torch.Tensor,
        coord_noise: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        target = coord_noise if self.cfg.coord_mode == "noise" else coord_target
        sq = (coord_pred - target).square().sum(dim=-1)
        m = atom_mask.to(sq.dtype)
        return (sq * m).sum() / m.sum().clamp_min(1.0)

    def bond_loss(
        self,
        bond_logits: torch.Tensor,
        bond_gt: torch.Tensor,
        aa_mask: torch.Tensor,
    ) -> torch.Tensor:
        n = bond_logits.shape[-1]
        triu = torch.triu(torch.ones(n, n, dtype=torch.bool, device=bond_logits.device), diagonal=1)
        valid = aa_mask.bool() & triu.unsqueeze(0)
        if not bool(valid.any()):
            return bond_logits.sum() * 0.0
        logits = bond_logits[valid]
        labels = bond_gt.bool()[valid].to(logits.dtype)
        pos_weight: torch.Tensor | None = None
        if self.cfg.bond_pos_weight > 0:
            pos_weight = torch.as_tensor(
                self.cfg.bond_pos_weight, dtype=logits.dtype, device=logits.device
            )
        else:
            n_pos = labels.sum()
            if float(n_pos) > 0:
                pos_weight = ((labels.numel() - n_pos) / n_pos).clamp(1.0, 50.0).detach()
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)

    def forward(
        self,
        out: ClosedLoopOutput,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        cfg = self.cfg
        targets = batch["targets"]
        total = targets.new_zeros(())
        parts: dict[str, float] = {}

        if cfg.w_prop != 0.0:
            l_prop = self.property_loss(out.prop, targets)
            total = total + cfg.w_prop * l_prop
            parts["prop"] = float(l_prop.detach())

        aux = out.aux
        if aux:
            if "atom_logits" in aux:
                if cfg.w_mask != 0.0:
                    l_mask = self.mask_loss(
                        aux["atom_logits"], batch["atom_class"].long(), aux["masked_atoms"]
                    )
                    total = total + cfg.w_mask * l_mask
                    parts["mask"] = float(l_mask.detach())
                else:
                    total = total + aux["atom_logits"].sum() * 0.0
            if "coord_pred" in aux:
                if cfg.w_coord != 0.0:
                    l_coord = self.coord_loss(
                        aux["coord_pred"], aux["coord_target"], aux["coord_noise"], aux["atom_mask"]
                    )
                    total = total + cfg.w_coord * l_coord
                    parts["coord"] = float(l_coord.detach())
                else:
                    total = total + aux["coord_pred"].sum() * 0.0
            if "bond_logits" in aux:
                if cfg.w_bond != 0.0:
                    l_bond = self.bond_loss(
                        aux["bond_logits"], batch["bond_gt"].bool(), aux["aa_mask"]
                    )
                    total = total + cfg.w_bond * l_bond
                    parts["bond"] = float(l_bond.detach())
                else:
                    total = total + aux["bond_logits"].sum() * 0.0

        parts["task_total"] = float(total.detach())
        return total, parts


def reconstruct_target_tau_rad(plan: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reconstruct exact DFT dihedral angle ``tau_DFT = mu[basin] + delta`` (radians)."""
    basin = plan["quad_basin"].long()
    n_cls = max(MAX_BASIN_CLASSES, int(basin.max().item())) if bool((basin > 0).any()) else MAX_BASIN_CLASSES
    centers = default_centers(
        plan["quad_type"].long(),
        plan.get("quad_ring"),
        n_classes=n_cls,
        device=basin.device,
        dtype=torch.float32,
    )
    mu = centers.gather(-1, basin.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return mu + plan["quad_delta"].float()


def compute_geometry_supervision_loss(
    out: ClosedLoopOutput,
    plan: dict[str, torch.Tensor],
    *,
    active_plane_types: tuple[int, ...] = PLANE_TYPE_IDS,
    use_stay_slot: bool = True,
    pos_init: torch.Tensor | None = None,
    bond_idx: torch.Tensor | None = None,
    bond_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-round geometry supervision (basin CE + hurdle L1, or (cos, sin) MSE for cont/cart)."""
    if not out.pos_rounds:
        return out.prop.sum() * 0.0, {}

    basin = plan["quad_basin"].long()
    plane_type = plan["quad_type"].long()
    active_qm = active_plane_unit_mask(plan["quad_mask"].bool(), plane_type, active_plane_types)
    unit_mask = active_qm & (basin > 0)
    if not bool(unit_mask.any()):
        # Keep refinement head parameters in DDP autograd graph with 0 gradient
        # if this rank's micro-batch contains only rigid molecules (0 rotatable planes).
        zero_anchor = out.prop.sum() * 0.0
        for h in out.head_rounds:
            for val in h.values():
                if torch.is_tensor(val) and val.requires_grad:
                    zero_anchor = zero_anchor + val.sum() * 0.0
        for pr in out.pos_rounds:
            if pr.requires_grad:
                zero_anchor = zero_anchor + pr.sum() * 0.0
        return zero_anchor, {}

    has_basin_head = bool(out.head_rounds) and any("refine_logits" in h for h in out.head_rounds)
    if has_basin_head:
        n_cls = out.head_rounds[0]["refine_logits"].shape[-1] - 1
        valid = valid_class_mask(plane_type, n_cls, use_stay_slot=use_stay_slot)
        total = out.head_rounds[0]["refine_logits"].sum() * 0.0
        last_parts: dict[str, float] = {}
        n_r = 0
        for h in out.head_rounds:
            if "refine_logits" not in h:
                continue
            n_r += 1
            ce, ce_parts = masked_basin_ce(
                h["refine_logits"], basin, valid, unit_mask, plane_type=plane_type
            )
            l1 = masked_basin_hurdle_l1(
                h["refine_delta"], basin, plan["quad_delta"], unit_mask
            )
            total = total + ce + l1
            last_parts = {**ce_parts, "mag_l1": float(l1.detach())}
        return total / max(1, n_r), last_parts

    # Continuous / Cartesian head ablations: supervise (cos tau, sin tau) against reconstructed tau_DFT
    with torch.no_grad():
        tau_dft = reconstruct_target_tau_rad(plan)
        target_cs = torch.stack([torch.cos(tau_dft), torch.sin(tau_dft)], dim=-1)
    m = unit_mask.unsqueeze(-1).to(target_cs.dtype)
    denom = (unit_mask.to(target_cs.dtype).sum() * 2.0).clamp_min(1.0)
    total_mse = out.pos_rounds[-1].sum() * 0.0
    for pos_r in out.pos_rounds:
        cos_p, sin_p = batch_torsion_cossin(pos_r, plan["quads"])
        pred_cs = torch.stack([cos_p, sin_p], dim=-1)
        round_loss = ((pred_cs - target_cs).square() * m).sum() / denom
        if pos_init is not None and bond_idx is not None and bond_mask is not None:
            bm = bond_mask.bool()
            if bool(bm.any()):
                ar = torch.arange(pos_r.shape[0], device=pos_r.device).unsqueeze(1)
                bi = bond_idx.long().clamp_min(0)
                r0 = safe_norm(pos_init.float()[ar, bi[..., 1]] - pos_init.float()[ar, bi[..., 0]])
                rr = safe_norm(pos_r.float()[ar, bi[..., 1]] - pos_r.float()[ar, bi[..., 0]])
                bond_mse = ((rr - r0).square() * bm.to(rr.dtype)).sum() / bm.to(rr.dtype).sum().clamp_min(1.0)
                round_loss = round_loss + bond_mse
        total_mse = total_mse + round_loss
    return total_mse / len(out.pos_rounds), {}


@torch.no_grad()
def compute_plane_tau_error_sums(
    pos: torch.Tensor,
    plan: dict[str, torch.Tensor],
) -> dict[str, tuple[float, int]]:
    """Return exact ``{plane_type_name: (sum_abs_err_deg, count)}`` against ``tau_DFT``."""
    basin = plan["quad_basin"].long()
    valid = plan["quad_mask"].bool() & (basin > 0)
    if not bool(valid.any()):
        return {}

    cos_p, sin_p = batch_torsion_cossin(pos.float(), plan["quads"])
    tau_p = torch.atan2(sin_p, cos_p)
    tau_d = reconstruct_target_tau_rad(plan)
    err_deg = torch.rad2deg(torch.atan2(torch.sin(tau_p - tau_d), torch.cos(tau_p - tau_d))).abs()

    ptype = plan["quad_type"].long()
    out: dict[str, tuple[float, int]] = {}
    out["all"] = (float(err_deg[valid].sum()), int(valid.sum()))
    for tid in PLANE_TYPE_IDS:
        mt = valid & (ptype == tid)
        cnt = int(mt.sum())
        if cnt > 0:
            out[PLANE_TYPE_NAMES[tid]] = (float(err_deg[mt].sum()), cnt)
    return out


@torch.no_grad()
def compute_plane_geom_basin_hits(
    pos: torch.Tensor,
    plan: dict[str, torch.Tensor],
) -> tuple[float, int]:
    """Return ``(n_correct_basins, n_labeled_planes)`` for ``pos``'s nearest calibrated DFT basin."""
    basin = plan["quad_basin"].long()
    ptype = plan["quad_type"].long()
    valid = plan["quad_mask"].bool() & (basin > 0)
    total = int(valid.sum())
    if total == 0:
        return 0.0, 0

    cos_p, sin_p = batch_torsion_cossin(pos.float(), plan["quads"])
    tau_p = torch.atan2(sin_p, cos_p).unsqueeze(-1)
    n_cls = max(MAX_BASIN_CLASSES, int(basin.max().item()))
    centers = default_centers(
        ptype, plan.get("quad_ring"), n_classes=n_cls, device=pos.device, dtype=torch.float32
    )[..., 1:]
    valid_real = valid_class_mask(ptype, n_cls, use_stay_slot=False)[..., 1:]
    diff = torch.atan2(torch.sin(tau_p - centers), torch.cos(tau_p - centers)).abs()
    diff = diff.masked_fill(~valid_real, float("inf"))
    nearest_cls = diff.argmin(dim=-1) + 1
    hits = float(((nearest_cls == basin) & valid).sum().item())
    return hits, total
