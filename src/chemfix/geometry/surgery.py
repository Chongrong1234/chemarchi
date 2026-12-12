"""Differentiable Rodrigues subtree surgery and SO(3) execution-order verification."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .head import default_centers, valid_class_mask
from .ops import angle_wrap, batch_torsion_cossin


def rotate_subtree(
    pos: torch.Tensor,
    pivot: torch.Tensor,
    axis: torch.Tensor,
    theta: torch.Tensor,
    sub_mask: torch.Tensor,
    op_mask: torch.Tensor,
) -> torch.Tensor:
    """Rotate selected subtree atoms around ``(pivot, axis)`` by ``theta`` radians."""
    b = pos.shape[0]
    th = (theta * op_mask.to(theta.dtype)).view(b, 1, 1)
    cos_th, sin_th = torch.cos(th), torch.sin(th)
    rel = pos - pivot.unsqueeze(1)
    ax = axis.unsqueeze(1)
    proj = (ax * rel).sum(dim=-1, keepdim=True)
    rot = (
        rel * cos_th
        + torch.cross(ax.expand_as(rel), rel, dim=-1) * sin_th
        + ax * proj * (1.0 - cos_th)
    )
    cand = pivot.unsqueeze(1) + rot
    return torch.where(sub_mask.unsqueeze(-1), cand, pos)


def apply_torsion_surgery(
    pos: torch.Tensor,
    plan: dict[str, torch.Tensor],
    dtau: torch.Tensor,
    atom_mask: torch.Tensor,
    *,
    order_mode: str = "topo",
) -> torch.Tensor:
    """Apply dihedral increments ``dtau`` ``(B, Q)`` sequentially via Rodrigues subtree surgery.

    Because 3D rotations in SO(3) do not commute, rotating an inner bond moves
    the axes and pivots of outer bonds inside its subtree. Under ``order_mode='topo'``
    (default), the offline plan is executed in BFS root->leaf depth order and each step
    recomputes its axis ``(f -> r)`` from the updated coordinates, preserving all covalent
    bond lengths and bond angles isometrically while remaining fully differentiable.

    Zero-training internal ablation modes:
      - ``'topo'``: canonical BFS topological depth order with live axis recomputation.
      - ``'reverse'``: reversed leaf->root execution order with live axis recomputation
        (isometric on covalent bond lengths, but violates non-commutative SO(3) ordering).
      - ``'frozen_axis'``: freezes all bond pivots & axes to initial ``pos`` before sequential
        updates (demonstrates covalent bond tearing when live axis recomputation is ablated).
    """
    if order_mode not in ("topo", "reverse", "frozen_axis"):
        raise ValueError(
            f"order_mode must be 'topo', 'reverse', or 'frozen_axis', got {order_mode!r}"
        )
    b = pos.shape[0]
    ar = torch.arange(b, device=pos.device)
    quads = plan["quads"].long()
    quad_sub = plan["quad_sub"].bool()
    quad_mask = plan["quad_mask"].bool()
    valid_atoms = atom_mask.bool()
    q_len = quads.shape[1]

    curr = pos
    if order_mode == "frozen_axis":
        ar_col = ar.unsqueeze(1)
        f_all = quads[:, :, 1].clamp_min(0)
        r_all = quads[:, :, 2].clamp_min(0)
        pivots_frozen = pos[ar_col, f_all]
        axes_frozen = F.normalize(pos[ar_col, r_all] - pivots_frozen, dim=-1)
        for q in range(q_len):
            curr = rotate_subtree(
                curr,
                pivots_frozen[:, q],
                axes_frozen[:, q],
                dtau[:, q],
                quad_sub[:, q] & valid_atoms,
                quad_mask[:, q],
            )
        return curr

    q_iter = range(q_len - 1, -1, -1) if order_mode == "reverse" else range(q_len)
    for q in q_iter:
        f_idx = quads[:, q, 1].clamp_min(0)
        r_idx = quads[:, q, 2].clamp_min(0)
        axis = F.normalize(curr[ar, r_idx] - curr[ar, f_idx], dim=-1)
        curr = rotate_subtree(
            curr,
            curr[ar, f_idx],
            axis,
            dtau[:, q],
            quad_sub[:, q] & valid_atoms,
            quad_mask[:, q],
        )
    return curr


def accumulate_delta_cond(
    dtau: torch.Tensor,
    quads: torch.Tensor,
    quad_mask: torch.Tensor,
    n_atoms: int,
    prev: torch.Tensor | None = None,
) -> torch.Tensor:
    """Accumulate detached ``(sin dtau, cos dtau)`` history per atom across rounds."""
    b, q = dtau.shape
    sc = torch.stack([torch.sin(dtau), torch.cos(dtau)], dim=-1)
    sc = sc * quad_mask.unsqueeze(-1).to(sc.dtype)
    acc = dtau.new_zeros(b, n_atoms, 2)
    for corner in range(4):
        idx = quads[..., corner].long().clamp_min(0).unsqueeze(-1).expand(b, q, 2)
        acc.scatter_add_(1, idx, sc)
    if prev is not None:
        acc = acc + prev
    return acc.detach()


def check_plan_order_torch(plan: dict[str, torch.Tensor]) -> bool:
    """Verify ``axis(j) subseteq subtree(i) => i < j`` across a collated plan batch."""
    quads = plan["quads"].long()
    quad_sub = plan["quad_sub"].bool()
    quad_mask = plan["quad_mask"].bool()
    b, q, n = quad_sub.shape
    eye = torch.eye(q, dtype=torch.bool, device=quads.device).unsqueeze(0)
    sub_valid = quad_mask.unsqueeze(-1) & quad_sub  # (B, Q, N)

    # 2-atom rotation axis containment check (f, r)
    axis_oh = torch.zeros(b, q, n, dtype=torch.bool, device=quads.device)
    for corner in (1, 2):
        axis_oh.scatter_(
            2,
            quads[..., corner].clamp_min(0).unsqueeze(-1),
            quad_mask.unsqueeze(-1),
        )
    # axis(j) subseteq subtree(i): both endpoints of j are in subtree(i)
    axis_cnt = (sub_valid.unsqueeze(2).int() & axis_oh.unsqueeze(1).int()).sum(dim=-1)
    contains = (axis_cnt == 2) & quad_mask.unsqueeze(1) & quad_mask.unsqueeze(2) & ~eye
    idx = torch.arange(q, device=quads.device)
    executes_after = idx.view(1, -1, 1) > idx.view(1, 1, -1)
    return not bool((contains & executes_after).any())


@torch.no_grad()
def sample_torsion_conformer_batch(
    pos: torch.Tensor,
    plan: dict[str, torch.Tensor],
    atom_mask: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    jitter_deg: float = 8.0,
) -> torch.Tensor:
    """Sample an independent isometric torsion-basin conformer batch via SO(3) surgery.

    Used for equal-compute test-time K-conformer ensembling baselines (comparing K
    forwards of an R=0 model against R=K-1 closed-loop refinement rounds).
    """
    b, q_len, _ = plan["quads"].shape
    quads = plan["quads"].long()
    quad_sub = plan["quad_sub"].bool()
    quad_mask = plan["quad_mask"].bool()
    ptype = plan["quad_type"].long()
    valid_atoms = atom_mask.bool()
    if not bool(quad_mask.any()):
        return pos.clone()

    centers = default_centers(
        ptype, plan.get("quad_ring"), device=pos.device, dtype=torch.float32
    )
    valid_real = valid_class_mask(ptype, centers.shape[-1] - 1, use_stay_slot=False)
    rand_scores = torch.rand(centers.shape, device=pos.device, dtype=torch.float32, generator=generator)
    rand_scores = rand_scores.masked_fill(~valid_real, -1.0)
    chosen_slot = rand_scores.argmax(dim=-1, keepdim=True)
    mu_target = centers.gather(-1, chosen_slot).squeeze(-1)
    if jitter_deg > 0.0:
        noise = torch.randn(
            (b, q_len), device=pos.device, dtype=torch.float32, generator=generator
        ) * math.radians(jitter_deg)
        mu_target = mu_target + noise

    ar = torch.arange(b, device=pos.device)
    curr = pos.float().clone()
    for q in range(q_len):
        op_m = quad_mask[:, q]
        if not bool(op_m.any()):
            continue
        cos_q, sin_q = batch_torsion_cossin(curr, quads[:, q : q + 1])
        tau_curr = torch.atan2(sin_q[:, 0], cos_q[:, 0])
        dtau_q = angle_wrap(mu_target[:, q] - tau_curr)
        f_idx = quads[:, q, 1].clamp_min(0)
        r_idx = quads[:, q, 2].clamp_min(0)
        axis = F.normalize(curr[ar, r_idx] - curr[ar, f_idx], dim=-1)
        curr = rotate_subtree(
            curr,
            curr[ar, f_idx],
            axis,
            dtau_q,
            quad_sub[:, q] & valid_atoms,
            op_m,
        )
    return curr
