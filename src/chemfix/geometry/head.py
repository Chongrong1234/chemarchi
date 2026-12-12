"""Basin-attractor dual refinement head (direction x magnitude + ST-Gumbel)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import (
    BASIN_CENTERS_RAD,
    MAX_BASIN_CLASSES,
    N_PLANE_TYPES,
    PLANE_RING,
    PLANE_TYPE_IDS,
    PLANE_TYPE_NAMES,
    RING_PUCKER_CENTERS_RAD,
    RING_PUCKER_N_CLASSES,
)
from .ops import angle_wrap


def st_gumbel(
    logits: torch.Tensor,
    tau: float | torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Straight-Through Gumbel-Softmax (hard one-hot forward, soft gradient backward)."""
    lg = logits
    if valid is not None:
        lg = lg.masked_fill(~valid, torch.finfo(lg.dtype).min)
    tau_t = torch.as_tensor(tau, dtype=lg.dtype, device=lg.device)
    if bool((tau_t <= 0).all()):
        idx = lg.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(lg).scatter(-1, idx, 1.0)
    u = torch.rand_like(lg).clamp(1e-10, 1.0 - 1e-7)
    g = -torch.log(-torch.log(u) + 1e-10)
    y_soft = F.softmax((lg + g) / tau_t, dim=-1)
    idx = y_soft.argmax(dim=-1, keepdim=True)
    y_hard = torch.zeros_like(lg).scatter(-1, idx, 1.0)
    return y_hard - y_soft.detach() + y_soft


def default_centers(
    plane_type: torch.Tensor,
    ring_size: torch.Tensor | None,
    n_classes: int = MAX_BASIN_CLASSES,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build ``(B, Q, C+1)`` basin centers (slot 0 = stay placeholder, slots 1..C = basins)."""
    b, q = plane_type.shape
    dev = device if device is not None else plane_type.device
    centers = torch.zeros(b, q, n_classes + 1, device=dev, dtype=dtype)
    for ptype, cs in BASIN_CENTERS_RAD.items():
        m = (plane_type == ptype).unsqueeze(-1)
        row = torch.zeros(n_classes + 1, device=dev, dtype=dtype)
        row[1 : len(cs) + 1] = torch.as_tensor(cs, device=dev, dtype=dtype)
        centers = torch.where(m, row.view(1, 1, -1), centers)

    if ring_size is not None:
        m = (plane_type == PLANE_RING).unsqueeze(-1)
        mag = torch.zeros(b, q, device=dev, dtype=dtype)
        for size, rad in RING_PUCKER_CENTERS_RAD.items():
            mag = torch.where(
                ring_size == int(size),
                torch.as_tensor(rad, device=dev, dtype=dtype),
                mag,
            )
        pair = torch.stack([mag, -mag], dim=-1)
        padded = F.pad(pair, (1, max(0, n_classes - RING_PUCKER_N_CLASSES)))
        centers = torch.where(m, padded[..., : n_classes + 1], centers)
    return centers


def valid_class_mask(
    plane_type: torch.Tensor,
    n_classes: int = MAX_BASIN_CLASSES,
    *,
    use_stay_slot: bool = True,
) -> torch.Tensor:
    """Return ``(B, Q, C+1)`` valid class slots (slot 0 stay optional on active planes)."""
    slots = torch.arange(n_classes + 1, device=plane_type.device)
    valid = (slots.view(1, 1, -1) == 0).expand(*plane_type.shape, n_classes + 1).clone()
    stay_cond = (slots == 0) if use_stay_slot else torch.zeros_like(slots, dtype=torch.bool)
    for ptype, cs in BASIN_CENTERS_RAD.items():
        row = stay_cond | ((slots >= 1) & (slots <= len(cs)))
        valid = torch.where((plane_type == ptype).unsqueeze(-1), row.view(1, 1, -1), valid)
    ring_row = stay_cond | ((slots >= 1) & (slots <= RING_PUCKER_N_CLASSES))
    valid = torch.where((plane_type == PLANE_RING).unsqueeze(-1), ring_row.view(1, 1, -1), valid)
    return valid


def active_plane_unit_mask(
    quad_mask: torch.Tensor,
    quad_type: torch.Tensor,
    active_plane_types: tuple[int, ...] = PLANE_TYPE_IDS,
) -> torch.Tensor:
    """Filter ``quad_mask`` to only planes belonging to ``active_plane_types``."""
    qm = quad_mask.bool()
    if set(active_plane_types) >= set(PLANE_TYPE_IDS):
        return qm
    qt = quad_type.long()
    allowed = torch.zeros_like(qm)
    for tid in active_plane_types:
        allowed = allowed | (qt == int(tid))
    return qm & allowed


def masked_basin_ce(
    logits: torch.Tensor,
    true_cls: torch.Tensor,
    valid: torch.Tensor,
    unit_mask: torch.Tensor,
    plane_type: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Cross-entropy over valid basin classes with per-plane-type breakdown."""
    lg = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
    nll = F.cross_entropy(
        lg.reshape(-1, lg.shape[-1]).float(),
        true_cls.reshape(-1).clamp_min(0),
        reduction="none",
    ).reshape(logits.shape[:2])
    m = unit_mask.to(nll.dtype)
    loss = (nll * m).sum() / m.sum().clamp_min(1.0)

    parts: dict[str, float] = {}
    if plane_type is not None:
        for ptype in PLANE_TYPE_IDS:
            mt = m * (plane_type == ptype).to(m.dtype)
            if float(mt.sum()) > 0:
                name = PLANE_TYPE_NAMES[ptype]
                parts[f"dir_ce_{name}"] = float(((nll * mt).sum() / mt.sum()).detach())
    return loss, parts


def masked_basin_hurdle_l1(
    delta_all: torch.Tensor,
    true_cls: torch.Tensor,
    true_delta: torch.Tensor,
    unit_mask: torch.Tensor,
) -> torch.Tensor:
    """True hurdle L1 supervision on ``delta_all[..., c_true]`` (slots 1..C).

    Supervises only the ground-truth basin's offset prediction so slot 0 ('stay')
    is never polluted by non-zero offset supervision and ``mag_head`` learns
    accurate within-basin offsets from step 1.
    """
    idx = true_cls.long().clamp(0, delta_all.shape[-1] - 1).unsqueeze(-1)
    pred_delta = delta_all.float().gather(-1, idx).squeeze(-1)
    m = unit_mask.to(pred_delta.dtype)
    return ((pred_delta - true_delta.float()).abs() * m).sum() / m.sum().clamp_min(1.0)


class BasinRefineHead(nn.Module):
    """Basin-attractor direction x magnitude dual head with slot-0 stay identity prior.

    - Direction head predicts logits over ``0 (stay) + 1..C (calibrated DFT basins)``,
      zero-initialized with ``bias[0] = +0.1`` so step-0 argmax deterministically
      picks slot 0 ('stay').
    - Magnitude head predicts bounded within-basin offsets ``tanh(MLP(feat)) * delta_limit``
      (default +-30 deg; slot 0 forced to 0 so 'stay' is an exact identity),
      zero-initialized at start.
    - Step increment: ``dtau = clip(wrap(mu_{c*} + delta_{c*} - tau_r), +-step_limit)``.
    """

    def __init__(
        self,
        d_endpoint: int,
        hidden_dim: int = 512,
        n_classes: int = MAX_BASIN_CLASSES,
        n_types: int = N_PLANE_TYPES,
        delta_limit_deg: float = 30.0,
        step_limit_deg: float = 60.0,
        *,
        forward_mode: str = "st_gumbel",
        use_stay_slot: bool = True,
        use_mag_offset: bool = True,
    ) -> None:
        super().__init__()
        if forward_mode not in ("st_gumbel", "soft_expectation", "lock_nearest_basin"):
            raise ValueError(f"Unsupported forward_mode: {forward_mode!r}")
        self.n_classes = n_classes
        self.n_types = n_types
        self.delta_limit = math.radians(delta_limit_deg)
        self.step_limit = math.radians(step_limit_deg)
        self.forward_mode = forward_mode
        self.use_stay_slot = bool(use_stay_slot)
        self.use_mag_offset = bool(use_mag_offset)

        in_dim = 4 * d_endpoint + 2 + n_types
        self.dir_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_classes + 1),
        )
        self.mag_head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_classes + 1),
        )
        for head in (self.dir_head, self.mag_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        if self.use_stay_slot:
            with torch.no_grad():
                self.dir_head[-1].bias[0] = 0.1

    def forward(
        self,
        quad_repr: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
        plane_type: torch.Tensor,
        ring_size: torch.Tensor | None = None,
        *,
        gumbel_tau: float = 0.0,
        unit_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        type_oh = F.one_hot(
            plane_type.long().clamp(0, self.n_types),
            self.n_types + 1,
        )[..., 1:].to(quad_repr.dtype)
        feat = torch.cat(
            [
                quad_repr,
                cos_t.unsqueeze(-1).to(quad_repr.dtype),
                sin_t.unsqueeze(-1).to(quad_repr.dtype),
                type_oh,
            ],
            dim=-1,
        )

        tau_now = torch.atan2(sin_t, cos_t)
        base_centers = default_centers(
            plane_type.long(),
            ring_size.long() if ring_size is not None else None,
            self.n_classes,
            device=quad_repr.device,
            dtype=torch.float32,
        )
        centers = torch.cat([tau_now.float().unsqueeze(-1), base_centers[..., 1:]], dim=-1)
        valid = valid_class_mask(
            plane_type.long(), self.n_classes, use_stay_slot=self.use_stay_slot
        )

        logits = self.dir_head(feat)
        raw_delta = torch.tanh(self.mag_head(feat)) * self.delta_limit
        if not self.use_mag_offset:
            raw_delta = raw_delta * 0.0
        # Multiply slot 0 by 0.0 (rather than detached zeros_like) so selecting 'stay'
        # is an exact identity while keeping mag_head in the DDP autograd graph even
        # on micro-batches with zero rotatable planes.
        stay_zero = raw_delta[..., :1] * 0.0
        delta = torch.cat([stay_zero, raw_delta[..., 1:]], dim=-1)

        if self.forward_mode == "soft_expectation":
            lg_soft = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
            tau_val = float(gumbel_tau) if float(gumbel_tau) > 1e-4 else 1.0
            weights = F.softmax(lg_soft.float() / tau_val, dim=-1)
            slot_dtau = angle_wrap(centers + delta.float() - tau_now.float().unsqueeze(-1))
            dtau = (weights * slot_dtau).sum(dim=-1).clamp(-self.step_limit, self.step_limit)
            dl_sel = (weights * delta.float()).sum(dim=-1)
            one_hot = weights
        elif self.forward_mode == "lock_nearest_basin":
            # Zero-training ablation: forbid cross-basin jumping; lock each plane to the
            # canonical basin 1..C closest to current tau_now and apply only mag_head offset.
            valid_real_slots = valid_class_mask(
                plane_type.long(), self.n_classes, use_stay_slot=False
            )[..., 1:]
            ang_dist = angle_wrap(base_centers[..., 1:] - tau_now.float().unsqueeze(-1)).abs()
            ang_dist = ang_dist.masked_fill(~valid_real_slots, float("inf"))
            near_slot = ang_dist.argmin(dim=-1, keepdim=True) + 1
            one_hot = torch.zeros_like(logits).scatter(-1, near_slot, 1.0)
            mu_sel = (one_hot.float() * centers).sum(dim=-1)
            dl_sel = (one_hot.float() * delta.float()).sum(dim=-1)
            dtau = angle_wrap(mu_sel + dl_sel - tau_now.float()).clamp(
                -self.step_limit, self.step_limit
            )
        else:
            one_hot = st_gumbel(logits, gumbel_tau, valid=valid)
            mu_sel = (one_hot.float() * centers).sum(dim=-1)
            dl_sel = (one_hot.float() * delta.float()).sum(dim=-1)
            dtau = angle_wrap(mu_sel + dl_sel - tau_now.float()).clamp(
                -self.step_limit, self.step_limit
            )

        with torch.no_grad():
            lg_masked = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
            probs = F.softmax(lg_masked.float(), dim=-1)
            pred_cls = (
                probs.argmax(dim=-1)
                if self.forward_mode == "soft_expectation"
                else one_hot.argmax(dim=-1)
            )
            conf = probs.max(dim=-1).values.to(logits.dtype)
            # Top-1 prediction strictly over real DFT basins 1..C for Prior Gate (Gate 4) audit
            if self.forward_mode == "lock_nearest_basin":
                basin_pred = one_hot.argmax(dim=-1)
            else:
                valid_real = valid_class_mask(
                    plane_type.long(), self.n_classes, use_stay_slot=False
                )[..., 1:]
                lg_real = logits[..., 1:].masked_fill(~valid_real, torch.finfo(logits.dtype).min)
                basin_pred = lg_real.argmax(dim=-1) + 1

        if unit_mask is not None:
            um = unit_mask.bool()
            dtau = dtau * um.to(dtau.dtype)
            conf = conf * um.to(conf.dtype)

        info = {
            "refine_logits": logits,
            "refine_delta": delta,
            "refine_one_hot": one_hot,
            "refine_cls": pred_cls,
            "refine_basin_pred": basin_pred,
            "refine_conf": conf,
            "refine_delta_applied": dl_sel,
        }
        return dtau, info


class ContinuousRefineHead(nn.Module):
    """Feature- and capacity-matched continuous signed ``tanh * step_limit`` head (ablation E2a).

    Receives the exact same ``[quad_repr, cos_t, sin_t, plane_type_onehot]`` inputs and
    matched dual-branch MLP capacity as ``BasinRefineHead`` so ``E2a`` isolates discrete
    basin attraction vs continuous regression without feature or capacity confounders.
    """

    def __init__(
        self,
        d_endpoint: int,
        hidden_dim: int = 512,
        step_limit_deg: float = 60.0,
        n_types: int = N_PLANE_TYPES,
    ) -> None:
        super().__init__()
        self.n_types = n_types
        self.step_limit = math.radians(step_limit_deg)
        in_dim = 4 * d_endpoint + 2 + n_types
        self.branch_a = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.branch_b = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        for br in (self.branch_a, self.branch_b):
            nn.init.zeros_(br[-1].weight)
            nn.init.zeros_(br[-1].bias)

    def forward(
        self,
        quad_repr: torch.Tensor,
        cos_t: torch.Tensor | None = None,
        sin_t: torch.Tensor | None = None,
        plane_type: torch.Tensor | None = None,
        *,
        unit_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b, q, _ = quad_repr.shape
        if cos_t is None:
            cos_t = quad_repr.new_ones(b, q)
        if sin_t is None:
            sin_t = quad_repr.new_zeros(b, q)
        if plane_type is None:
            type_oh = quad_repr.new_zeros(b, q, self.n_types)
        else:
            type_oh = F.one_hot(
                plane_type.long().clamp(0, self.n_types),
                self.n_types + 1,
            )[..., 1:].to(quad_repr.dtype)
        feat = torch.cat(
            [
                quad_repr,
                cos_t.unsqueeze(-1).to(quad_repr.dtype),
                sin_t.unsqueeze(-1).to(quad_repr.dtype),
                type_oh,
            ],
            dim=-1,
        )
        raw = (self.branch_a(feat) + self.branch_b(feat)).squeeze(-1)
        dtau = torch.tanh(raw).float() * self.step_limit
        if unit_mask is not None:
            dtau = dtau * unit_mask.bool().to(dtau.dtype)
        return dtau, {}


class CartesianRefineHead(nn.Module):
    """Direct 3D Cartesian coordinate update head (Uni-Mol+ style paradigm baseline).

    Predicts zero-centered bounded per-atom coordinate displacements ``Delta p in R^3``
    without internal-coordinate Rodrigues surgery, testing whether isometric torsion
    surgery outperforms free Cartesian regression on covalent geometry & downstream gap.
    """

    def __init__(
        self,
        d_atom: int,
        hidden_dim: int = 512,
        step_limit_angstrom: float = 0.5,
    ) -> None:
        super().__init__()
        self.step_limit = float(step_limit_angstrom)
        self.mlp = nn.Sequential(
            nn.Linear(d_atom, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        atom_repr: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        dpos = torch.tanh(self.mlp(atom_repr)).float() * self.step_limit
        w = atom_mask.bool().unsqueeze(-1).to(dpos.dtype)
        dpos = dpos * w
        mean_shift = dpos.sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (dpos - mean_shift) * w
