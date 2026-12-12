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
) -> torch.Tensor:
    """Return ``(B, Q, C+1)`` valid class slots (slot 0 stay is always valid)."""
    slots = torch.arange(n_classes + 1, device=plane_type.device)
    valid = (slots.view(1, 1, -1) == 0).expand(*plane_type.shape, n_classes + 1).clone()
    for ptype, cs in BASIN_CENTERS_RAD.items():
        row = (slots == 0) | ((slots >= 1) & (slots <= len(cs)))
        valid = torch.where((plane_type == ptype).unsqueeze(-1), row.view(1, 1, -1), valid)
    ring_row = (slots == 0) | ((slots >= 1) & (slots <= RING_PUCKER_N_CLASSES))
    valid = torch.where((plane_type == PLANE_RING).unsqueeze(-1), ring_row.view(1, 1, -1), valid)
    return valid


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
    ) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.n_types = n_types
        self.delta_limit = math.radians(delta_limit_deg)
        self.step_limit = math.radians(step_limit_deg)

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
        valid = valid_class_mask(plane_type.long(), self.n_classes)

        logits = self.dir_head(feat)
        raw_delta = torch.tanh(self.mag_head(feat)) * self.delta_limit
        # Multiply slot 0 by 0.0 (rather than detached zeros_like) so selecting 'stay'
        # is an exact identity while keeping mag_head in the DDP autograd graph even
        # on micro-batches with zero rotatable planes.
        stay_zero = raw_delta[..., :1] * 0.0
        delta = torch.cat([stay_zero, raw_delta[..., 1:]], dim=-1)

        one_hot = st_gumbel(logits, gumbel_tau, valid=valid)
        mu_sel = (one_hot.float() * centers).sum(dim=-1)
        dl_sel = (one_hot.float() * delta.float()).sum(dim=-1)
        dtau = angle_wrap(mu_sel + dl_sel - tau_now.float()).clamp(
            -self.step_limit, self.step_limit
        )

        with torch.no_grad():
            lg_masked = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
            probs = F.softmax(lg_masked.float(), dim=-1)
            pred_cls = one_hot.argmax(dim=-1)
            conf = probs.max(dim=-1).values.to(logits.dtype)

        if unit_mask is not None:
            um = unit_mask.bool()
            dtau = dtau * um.to(dtau.dtype)
            conf = conf * um.to(conf.dtype)

        info = {
            "refine_logits": logits,
            "refine_delta": delta,
            "refine_one_hot": one_hot,
            "refine_cls": pred_cls,
            "refine_conf": conf,
            "refine_delta_applied": dl_sel,
        }
        return dtau, info


class ContinuousRefineHead(nn.Module):
    """Continuous signed ``tanh * step_limit`` dihedral regression head (ablation E2a)."""

    def __init__(
        self,
        d_endpoint: int,
        hidden_dim: int = 512,
        step_limit_deg: float = 30.0,
    ) -> None:
        super().__init__()
        self.step_limit = math.radians(step_limit_deg)
        self.mlp = nn.Sequential(
            nn.Linear(4 * d_endpoint, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        quad_repr: torch.Tensor,
        unit_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dtau = torch.tanh(self.mlp(quad_repr).squeeze(-1)).float() * self.step_limit
        if unit_mask is not None:
            dtau = dtau * unit_mask.bool().to(dtau.dtype)
        return dtau, {}
