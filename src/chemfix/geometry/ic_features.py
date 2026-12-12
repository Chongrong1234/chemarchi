"""Analytic internal-coordinate feature encoders shared by Track A and Track B."""

from __future__ import annotations

import torch

from ..constants import IC_RBF_MAX, IC_RBF_MIN
from .ops import batch_torsion_cossin, safe_norm, shared_atom_index


def bond_ic_width(n_rbf: int) -> int:
    """Feature width of ``bond_ic_features``: ``[r_rbf(n_rbf) | cos_th, sin_th, n_th | cos_tau, sin_tau, n_tau]``."""
    return n_rbf + 6


def atom_ic_width(n_rbf: int) -> int:
    """Feature width of ``atom_ic_features``: ``[r_rbf(n_rbf), n_b | cos_th, sin_th, n_th | cos_tau, sin_tau, n_tau]``."""
    return n_rbf + 7


def _fixed_rbf(x: torch.Tensor, n_rbf: int) -> torch.Tensor:
    centers = torch.linspace(IC_RBF_MIN, IC_RBF_MAX, n_rbf, device=x.device, dtype=x.dtype)
    gamma = (n_rbf / (IC_RBF_MAX - IC_RBF_MIN)) ** 2
    shape = [1] * x.dim() + [n_rbf]
    return torch.exp(-gamma * (x.unsqueeze(-1) - centers.view(*shape)).square())


def _canonical_pair_key(idx: torch.Tensor, n_atoms: int) -> torch.Tensor:
    lo = torch.minimum(idx[..., 0], idx[..., 1])
    hi = torch.maximum(idx[..., 0], idx[..., 1])
    return lo * n_atoms + hi


def _neighbor_bond_angles(
    pos: torch.Tensor,
    bond_idx: torch.Tensor,
    bond_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(cos theta, sin theta, neigh_mask, shared_idx)`` for touching bond pairs."""
    b, m, _ = bond_idx.shape
    ar = torch.arange(b, device=pos.device)
    bi = bond_idx.long().clamp_min(0)
    shared = shared_atom_index(bi)  # (B, M, M)
    has_shared = shared >= 0
    safe_s = shared.clamp_min(0)

    i0, i1 = bi[..., 0], bi[..., 1]
    other1 = torch.where(i1[:, :, None] == safe_s, i0[:, :, None], i1[:, :, None]).expand(b, m, m)
    other2 = torch.where(i1[:, None, :] == safe_s, i0[:, None, :], i1[:, None, :]).expand(b, m, m)

    ar3 = ar.view(-1, 1, 1)
    p_s = pos[ar3, safe_s]
    v1 = pos[ar3, other1] - p_s
    v2 = pos[ar3, other2] - p_s
    denom = (safe_norm(v1) * safe_norm(v2)).clamp_min(1e-8)
    cos_th = ((v1 * v2).sum(dim=-1) / denom).clamp(-1.0, 1.0)

    neigh = has_shared & bond_mask.bool().unsqueeze(2) & bond_mask.bool().unsqueeze(1)
    w = neigh.to(cos_th.dtype)
    cos_th = cos_th * w
    sin_th = (1.0 - cos_th.square()).clamp_min(0.0).sqrt() * w
    return cos_th, sin_th, neigh, shared


def bond_ic_features(
    pos: torch.Tensor,
    bond_idx: torch.Tensor,
    bond_mask: torch.Tensor,
    quads: torch.Tensor | None = None,
    quad_mask: torch.Tensor | None = None,
    n_rbf: int = 16,
) -> torch.Tensor:
    """Compute bond-level internal-coordinate features ``(B, M, n_rbf + 6)`` for Track A."""
    b, n, _ = pos.shape
    m = bond_idx.shape[1]
    ar = torch.arange(b, device=pos.device).unsqueeze(1)
    bi = bond_idx.long().clamp_min(0)
    r = safe_norm(pos[ar, bi[..., 1]] - pos[ar, bi[..., 0]])
    out = torch.cat([_fixed_rbf(r, n_rbf), r.new_zeros(b, m, 6)], dim=-1)

    cos_th, sin_th, neigh, _ = _neighbor_bond_angles(pos, bi, bond_mask)
    ncnt = neigh.float().sum(dim=-1)
    out[..., n_rbf + 0] = cos_th.sum(dim=-1) / ncnt.clamp_min(1.0)
    out[..., n_rbf + 1] = sin_th.sum(dim=-1) / ncnt.clamp_min(1.0)
    out[..., n_rbf + 2] = ncnt.clamp(max=8.0) / 8.0

    if quads is not None and quad_mask is not None:
        qm = quad_mask.bool()
        cos_t, sin_t = batch_torsion_cossin(pos, quads)
        cos_t = cos_t * qm.to(cos_t.dtype)
        sin_t = sin_t * qm.to(sin_t.dtype)
        axis_keys = _canonical_pair_key(quads[..., 1:3].long().clamp_min(0), n)
        bond_keys = _canonical_pair_key(bi, n)
        hit = (axis_keys.unsqueeze(1) == bond_keys.unsqueeze(-1)) & qm.unsqueeze(1)
        tcnt = hit.float().sum(dim=-1)
        out[..., n_rbf + 3] = (cos_t.unsqueeze(1) * hit).sum(dim=-1) / tcnt.clamp_min(1.0)
        out[..., n_rbf + 4] = (sin_t.unsqueeze(1) * hit).sum(dim=-1) / tcnt.clamp_min(1.0)
        out[..., n_rbf + 5] = tcnt.clamp(max=4.0) / 4.0

    return out * bond_mask.bool().unsqueeze(-1).to(out.dtype)


def atom_ic_features(
    pos: torch.Tensor,
    bond_idx: torch.Tensor,
    bond_mask: torch.Tensor,
    atom_mask: torch.Tensor,
    quads: torch.Tensor | None = None,
    quad_mask: torch.Tensor | None = None,
    n_rbf: int = 16,
) -> torch.Tensor:
    """Compute atom-level internal-coordinate features ``(B, N, n_rbf + 7)`` for Track B."""
    b, n, _ = pos.shape
    m = bond_idx.shape[1]
    ar = torch.arange(b, device=pos.device)
    bi = bond_idx.long().clamp_min(0)
    bm = bond_mask.bool()

    r = safe_norm(pos[ar.unsqueeze(1), bi[..., 1]] - pos[ar.unsqueeze(1), bi[..., 0]])
    rbf = _fixed_rbf(r, n_rbf) * bm.unsqueeze(-1).to(r.dtype)

    rbf_acc = rbf.new_zeros(b * n, n_rbf)
    cnt = r.new_zeros(b * n)
    for endpoint in range(2):
        flat = (bi[..., endpoint] + ar.view(-1, 1) * n)[bm]
        rbf_acc.index_add_(0, flat, rbf[bm])
        cnt.index_add_(0, flat, r.new_ones(b, m)[bm])
    r_mean = (rbf_acc.view(b, n, n_rbf) / cnt.clamp_min(1.0).view(b, n, 1)) * (
        (cnt > 0).to(r.dtype).view(b, n, 1)
    )
    nb = cnt.clamp(max=6.0).view(b, n) / 6.0

    cos_th, sin_th, neigh, shared = _neighbor_bond_angles(pos, bi, bm)
    shared_flat = (shared.clamp_min(0) + ar.view(-1, 1, 1) * n).reshape(-1)
    w = neigh.to(r.dtype).reshape(-1)
    cos_acc = r.new_zeros(b * n).index_add_(0, shared_flat, cos_th.reshape(-1) * w)
    sin_acc = r.new_zeros(b * n).index_add_(0, shared_flat, sin_th.reshape(-1) * w)
    th_cnt = r.new_zeros(b * n).index_add_(0, shared_flat, w)
    has_th = (th_cnt > 0).to(r.dtype).view(b, n)
    cos_m = (cos_acc.view(b, n) / th_cnt.clamp_min(1.0).view(b, n)) * has_th
    sin_m = (sin_acc.view(b, n) / th_cnt.clamp_min(1.0).view(b, n)) * has_th
    th_n = th_cnt.clamp(max=6.0).view(b, n) / 6.0

    qcos = r.new_zeros(b * n)
    qsin = r.new_zeros(b * n)
    qcnt = r.new_zeros(b * n)
    if quads is not None and quad_mask is not None:
        qm = quad_mask.bool()
        cos_t, sin_t = batch_torsion_cossin(pos, quads)
        cos_t = cos_t * qm.to(cos_t.dtype)
        sin_t = sin_t * qm.to(sin_t.dtype)
        qm_f = qm.to(r.dtype).reshape(-1)
        for corner in range(4):
            flat = (quads[..., corner].long().clamp_min(0) + ar.view(-1, 1) * n).reshape(-1)
            qcos.index_add_(0, flat, cos_t.reshape(-1))
            qsin.index_add_(0, flat, sin_t.reshape(-1))
            qcnt.index_add_(0, flat, qm_f)
    has_q = (qcnt > 0).to(r.dtype).view(b, n)
    qcos_m = (qcos.view(b, n) / qcnt.clamp_min(1.0).view(b, n)) * has_q
    qsin_m = (qsin.view(b, n) / qcnt.clamp_min(1.0).view(b, n)) * has_q
    q_n = qcnt.clamp(max=6.0).view(b, n) / 6.0

    out = torch.cat(
        [
            r_mean,
            nb.unsqueeze(-1),
            cos_m.unsqueeze(-1),
            sin_m.unsqueeze(-1),
            th_n.unsqueeze(-1),
            qcos_m.unsqueeze(-1),
            qsin_m.unsqueeze(-1),
            q_n.unsqueeze(-1),
        ],
        dim=-1,
    )
    return out * atom_mask.bool().unsqueeze(-1).to(out.dtype)
