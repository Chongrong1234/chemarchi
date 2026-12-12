"""DeMol structural attention biases: Gaussian kernels, SPD, and dual-channel torsion."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry.ops import safe_norm, shared_atom_index


def gaussian_centers(n_kernels: int, width: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return evenly spaced Gaussian centers and widths over ``[0, width)``."""
    k = torch.arange(n_kernels, dtype=torch.float32)
    mu = width * k / n_kernels
    sigma = torch.full((n_kernels,), width / n_kernels, dtype=torch.float32)
    return mu, sigma


class GaussianBasis(nn.Module):
    """Pair-typed Gaussian radial basis kernel expansion."""

    def __init__(
        self,
        n_kernels: int = 128,
        width: float = 10.0,
        n_types_row: int = 14,
        n_types_col: int | None = None,
    ) -> None:
        super().__init__()
        mu, sigma = gaussian_centers(n_kernels, width)
        self.register_buffer("mu", mu)
        self.register_buffer("sigma", sigma)
        self.register_buffer("norm", -1.0 / (math.sqrt(2.0 * math.pi) * sigma))
        cols = n_types_row if n_types_col is None else n_types_col
        self.alpha = nn.Parameter(torch.ones(n_types_row, cols))
        self.beta = nn.Parameter(torch.zeros(n_types_row, cols))

    def forward(self, x: torch.Tensor, ti: torch.Tensor, tj: torch.Tensor) -> torch.Tensor:
        a = self.alpha[ti[:, :, None], tj[:, None, :]].unsqueeze(-1)
        b = self.beta[ti[:, :, None], tj[:, None, :]].unsqueeze(-1)
        z = (a * x.unsqueeze(-1) + b - self.mu) / self.sigma
        return self.norm * torch.exp(-0.5 * z * z)


class ScalarBasisEncoder(nn.Module):
    """Project ``(B, X, Y, K)`` basis expansions to ``(B, H, X, Y)`` attention biases."""

    def __init__(self, n_kernels: int, n_out: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_kernels, n_kernels)
        self.fc2 = nn.Linear(n_kernels, n_out)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(phi))).permute(0, 3, 1, 2)


class SPDEncoder(nn.Module):
    """Learnable shortest-path distance bucket embedding ``(B, X, Y) -> (B, H, X, Y)``."""

    def __init__(self, n_buckets: int, n_out: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_buckets, n_out)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward(self, spd: torch.Tensor) -> torch.Tensor:
        return self.emb(spd).permute(0, 3, 1, 2)


class AtomStructureEncoding(nn.Module):
    """Per-layer atom-channel bias ``Phi = Phi_dist + Phi_SPD``."""

    def __init__(self, n_kernels: int, n_bias_heads: int, spd_buckets: int) -> None:
        super().__init__()
        self.dist = ScalarBasisEncoder(n_kernels, n_bias_heads)
        self.spd = SPDEncoder(spd_buckets, n_bias_heads)

    def forward(self, phi_dist: torch.Tensor, spd: torch.Tensor) -> torch.Tensor:
        return self.dist(phi_dist) + self.spd(spd)


class BondStructureEncoding(nn.Module):
    """Per-layer bond-channel bias ``Phi_b = Phi_dist + Phi_SPD + Phi_tors (+ Phi_tors_sin)``."""

    def __init__(
        self,
        n_kernels: int,
        n_bias_heads: int,
        spd_buckets: int,
        tors_sin: bool = True,
    ) -> None:
        super().__init__()
        self.dist = ScalarBasisEncoder(n_kernels, n_bias_heads)
        self.spd = SPDEncoder(spd_buckets, n_bias_heads)
        self.tors = ScalarBasisEncoder(n_kernels, n_bias_heads)
        self.tors_sin = ScalarBasisEncoder(n_kernels, n_bias_heads) if tors_sin else None

    def forward(
        self,
        phi_dist: torch.Tensor,
        spd: torch.Tensor,
        phi_tors: torch.Tensor,
        phi_tors_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.dist(phi_dist) + self.spd(spd) + self.tors(phi_tors)
        if self.tors_sin is not None and phi_tors_sin is not None:
            out = out + self.tors_sin(phi_tors_sin)
        return out


class CrossStructureEncoding(nn.Module):
    """Atom-bond cross-attention structural bias."""

    def __init__(self, n_kernels: int, n_bias_heads: int, spd_buckets: int) -> None:
        super().__init__()
        self.dist = ScalarBasisEncoder(n_kernels, n_bias_heads)
        self.spd = SPDEncoder(spd_buckets, n_bias_heads)

    def forward(self, phi_dist: torch.Tensor, spd: torch.Tensor) -> torch.Tensor:
        return self.dist(phi_dist) + self.spd(spd)


def gather_atoms(pos: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather atom coordinates ``pos`` ``(B, N, 3)`` with arbitrary trailing index rank."""
    flat = idx.reshape(idx.shape[0], -1).unsqueeze(-1).expand(-1, -1, pos.shape[-1])
    out = torch.gather(pos, 1, flat)
    return out.reshape(*idx.shape, pos.shape[-1])


def _safe_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    denom = (safe_norm(a) * safe_norm(b)).clamp_min(1e-8)
    return (a * b).sum(dim=-1) / denom


def torsion_cosine(
    pos: torch.Tensor,
    bond_idx: torch.Tensor,
    shared: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-channel bond-pair angle cosine ``(B, M, M)``."""
    b, m, _ = bond_idx.shape
    if shared is None:
        shared = shared_atom_index(bond_idx)
    vecs = gather_atoms(pos, bond_idx[..., 1]) - gather_atoms(pos, bond_idx[..., 0])
    cos_far = _safe_cosine(vecs[:, :, None, :], vecs[:, None, :, :])

    has_shared = shared >= 0
    safe_s = torch.where(has_shared, shared, torch.zeros_like(shared))
    i0, i1 = bond_idx[..., 0], bond_idx[..., 1]
    other1 = torch.where(i1[:, :, None] == safe_s, i0[:, :, None], i1[:, :, None]).expand(b, m, m)
    other2 = torch.where(i1[:, None, :] == safe_s, i0[:, None, :], i1[:, None, :]).expand(b, m, m)
    p_s = gather_atoms(pos, safe_s)
    cos_adj = _safe_cosine(gather_atoms(pos, other1) - p_s, gather_atoms(pos, other2) - p_s)
    return torch.where(has_shared, cos_adj, cos_far).clamp(-1.0, 1.0)


def torsion_cossin_dual(
    pos: torch.Tensor,
    bond_idx: torch.Tensor,
    shared: torch.Tensor | None,
    spd_line: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chiral-aware dual-channel ``(cos, sin)`` torsion encoding for SPD==2 bond pairs."""
    b, m, _ = bond_idx.shape
    if shared is None:
        shared = shared_atom_index(bond_idx)
    i0, i1 = bond_idx[..., 0], bond_idx[..., 1]
    ar = torch.arange(b, device=pos.device)

    cos_ch = torsion_cosine(pos, bond_idx, shared)
    sin_ch = torch.zeros_like(cos_ch)

    eye = torch.eye(m, dtype=torch.bool, device=pos.device).unsqueeze(0)
    want = (spd_line == 2) & (shared < 0) & ~eye
    if bool(want.any()):
        i0r = i0[:, :, None].expand(b, m, m)
        i1r = i1[:, :, None].expand(b, m, m)
        i0c = i0[:, None, :].expand(b, m, m)
        i1c = i1[:, None, :].expand(b, m, m)
        hit = torch.zeros_like(want)
        s1_acc = torch.zeros_like(shared)
        s2_acc = torch.zeros_like(shared)
        a_acc = torch.zeros_like(shared)
        d_acc = torch.zeros_like(shared)

        for k in range(m):
            sik = shared[:, :, k].unsqueeze(-1)
            skj = shared[:, k, :].unsqueeze(1)
            ok = (sik >= 0) & (skj >= 0)
            new_hit = ok & ~hit
            hit |= ok
            s1_acc = torch.where(new_hit, sik.expand_as(s1_acc), s1_acc)
            s2_acc = torch.where(new_hit, skj.expand_as(s2_acc), s2_acc)
            a_k = torch.where(i1r == s1_acc, i0r, i1r)
            d_k = torch.where(i1c == s2_acc, i0c, i1c)
            a_acc = torch.where(new_hit, a_k, a_acc)
            d_acc = torch.where(new_hit, d_k, d_acc)

        valid = hit & want
        ar3 = ar.view(-1, 1, 1)
        p0 = pos[ar3, a_acc.clamp_min(0)]
        p1 = pos[ar3, s1_acc.clamp_min(0)]
        p2 = pos[ar3, s2_acc.clamp_min(0)]
        p3 = pos[ar3, d_acc.clamp_min(0)]

        b0 = p0 - p1
        b1 = p2 - p1
        b2 = p3 - p2
        b1n = F.normalize(b1, dim=-1)
        v = b0 - (b0 * b1n).sum(dim=-1, keepdim=True) * b1n
        w = b2 - (b2 * b1n).sum(dim=-1, keepdim=True) * b1n
        x = (v * w).sum(dim=-1)
        y = (torch.cross(b1n, v, dim=-1) * w).sum(dim=-1)
        nrm = (x.square() + y.square()).clamp_min(1e-16).sqrt()
        ok_nrm = valid & (nrm > 1e-6)
        cos_ch = torch.where(ok_nrm, (x / nrm).clamp(-1.0, 1.0), cos_ch)
        sin_ch = torch.where(ok_nrm, (y / nrm).clamp(-1.0, 1.0), sin_ch)
    return cos_ch, sin_ch


def masked_pool(
    x: torch.Tensor,
    mask: torch.Tensor,
    modes: tuple[str, ...] = ("mean", "sum"),
) -> torch.Tensor:
    """Pool ``(B, N, D)`` over valid entries of ``mask`` ``(B, N)``."""
    m = mask.unsqueeze(-1).to(x.dtype)
    denom = m.sum(dim=1).clamp_min(1.0)
    parts = []
    for mode in modes:
        tot = (x * m).sum(dim=1)
        parts.append(tot / denom if mode == "mean" else tot)
    return torch.cat(parts, dim=-1)
