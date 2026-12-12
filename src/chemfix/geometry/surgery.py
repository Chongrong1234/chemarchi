"""Differentiable Rodrigues subtree surgery and SO(3) execution-order verification."""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
) -> torch.Tensor:
    """Apply dihedral increments ``dtau`` ``(B, Q)`` sequentially in BFS depth order.

    Because 3D rotations in SO(3) do not commute, rotating an inner bond moves
    the axes and pivots of outer bonds inside its subtree. The offline plan is
    topologically sorted by depth, and each step recomputes its axis ``(f -> r)``
    from the updated coordinates, preserving all bond lengths and bond angles
    isometrically while remaining fully differentiable.
    """
    b = pos.shape[0]
    ar = torch.arange(b, device=pos.device)
    quads = plan["quads"].long()
    quad_sub = plan["quad_sub"].bool()
    quad_mask = plan["quad_mask"].bool()
    valid_atoms = atom_mask.bool()

    curr = pos
    for q in range(quads.shape[1]):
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
