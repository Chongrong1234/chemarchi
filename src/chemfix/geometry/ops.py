"""Differentiable 3D geometric primitives, masks, and steric clash loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..constants import ATOM_MASK_CUTOFF_ANGSTROM


def safe_norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-24) -> torch.Tensor:
    """Zero-safe L2 norm (avoids ``0 * inf = NaN`` backward gradient on padded zeros)."""
    return x.square().sum(dim=dim).clamp_min(eps).sqrt()


def angle_wrap(delta_rad: torch.Tensor) -> torch.Tensor:
    """Wrap radian angle differences into ``(-pi, pi]``."""
    return torch.atan2(torch.sin(delta_rad), torch.cos(delta_rad))


def pairwise_distance(pos: torch.Tensor) -> torch.Tensor:
    """Compute ``(B, N, N)`` Euclidean distance matrix from ``(B, N, 3)`` coordinates."""
    diff = pos.unsqueeze(2) - pos.unsqueeze(1)
    return (diff * diff).sum(dim=-1).clamp_min(1e-12).sqrt()


def zero_center_pos(pos: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """Subtract the valid-atom centroid per molecule and zero padded atom slots."""
    w = atom_mask.bool().unsqueeze(-1).to(pos.dtype)
    centroid = (pos * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (pos - centroid) * w


def aa_mask_from_pos(
    pos: torch.Tensor,
    bond_gt: torch.Tensor,
    atom_mask: torch.Tensor,
    cutoff: float = ATOM_MASK_CUTOFF_ANGSTROM,
) -> torch.Tensor:
    """Recompute structure-aware atom-pair mask (cutoff + covalent bonds + self)."""
    valid_atoms = atom_mask.bool()
    valid_pairs = valid_atoms.unsqueeze(2) & valid_atoms.unsqueeze(1)
    dist = pairwise_distance(pos)
    eye = torch.eye(pos.shape[1], dtype=torch.bool, device=pos.device).unsqueeze(0)
    return ((dist <= cutoff) | bond_gt.bool() | eye) & valid_pairs


def batch_torsion_cossin(
    pos: torch.Tensor,
    quads: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Authoritative signed dihedral ``(cos tau, sin tau)`` for ``quads`` ``(B, Q, 4)``.

    Matches ``chemfix.chem.dihedral.compute_dihedral_deg``: rotating ``subtree(r)``
    around ``normalize(p_r - p_f)`` by ``+theta`` shifts ``tau`` by ``+theta``.
    """
    ar = torch.arange(pos.shape[0], device=pos.device).view(-1, 1, 1)
    safe_q = quads.long().clamp_min(0)
    p = pos[ar, safe_q]  # (B, Q, 4, 3)
    b0 = p[..., 0, :] - p[..., 1, :]
    b1 = p[..., 2, :] - p[..., 1, :]
    b2 = p[..., 3, :] - p[..., 2, :]
    b1n = F.normalize(b1, dim=-1)
    v = b0 - (b0 * b1n).sum(dim=-1, keepdim=True) * b1n
    w = b2 - (b2 * b1n).sum(dim=-1, keepdim=True) * b1n
    x = (v * w).sum(dim=-1)
    y = (torch.cross(b1n, v, dim=-1) * w).sum(dim=-1)
    # Clamp before sqrt so padded zero quads have zero gradient instead of NaN
    nrm = (x.square() + y.square()).clamp_min(1e-16).sqrt()
    return x / nrm, y / nrm


def batch_angle_cos(pos: torch.Tensor, triples: torch.Tensor) -> torch.Tensor:
    """Cosine of bond angles ``(i, j, k)`` with vertex ``j`` for ``triples`` ``(B, K, 3)``."""
    ar = torch.arange(pos.shape[0], device=pos.device).unsqueeze(1)
    safe_t = triples.long().clamp_min(0)
    pi = pos[ar, safe_t[..., 0]]
    pj = pos[ar, safe_t[..., 1]]
    pk = pos[ar, safe_t[..., 2]]
    u = F.normalize(pi - pj, dim=-1)
    v = F.normalize(pk - pj, dim=-1)
    return (u * v).sum(dim=-1)


def shared_atom_index(bond_idx: torch.Tensor) -> torch.Tensor:
    """Line-graph shared endpoint index ``(B, M, M)``, ``-1`` if bonds do not touch."""
    i0, i1 = bond_idx[..., 0], bond_idx[..., 1]
    b, m, _ = bond_idx.shape
    shared = torch.full((b, m, m), -1, dtype=torch.long, device=bond_idx.device)
    for left, right in ((i0, i0), (i0, i1), (i1, i0), (i1, i1)):
        hit = left[:, :, None] == right[:, None, :]
        cand = left[:, :, None].expand(b, m, m)
        shared = torch.where(hit & (shared < 0), cand, shared)
    eye = torch.eye(m, dtype=torch.bool, device=bond_idx.device).unsqueeze(0)
    return shared.masked_fill(eye, -1)


def clash_loss(
    pos: torch.Tensor,
    atom_class: torch.Tensor,
    atom_mask: torch.Tensor,
    spd: torch.Tensor,
    d_min: float = 2.0,
) -> torch.Tensor:
    """Unilateral steric clash hinge ``mean(max(0, d_min - r_ij)^2)`` over non-1-2/1-3 heavy pairs."""
    heavy = (atom_class > 0) & atom_mask.bool()
    dist = pairwise_distance(pos)
    viol = (float(d_min) - dist).clamp_min(0.0).square()
    n = pos.shape[1]
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool, device=pos.device), diagonal=1)
    heavy_pairs = (heavy.unsqueeze(2) & heavy.unsqueeze(1)) & triu.unsqueeze(0)
    valid = heavy_pairs & (spd.long() > 2)
    if not bool(valid.any()):
        return viol.sum() * 0.0
    return (viol * valid).sum() / valid.sum().clamp_min(1)
