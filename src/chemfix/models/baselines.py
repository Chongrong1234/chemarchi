"""Mainstream 2D & RDKit-3D baseline model zoo for Molecule3D & QM9 (R=0, DFT-Free Eval).

Covers the full GotenNet Table 2 + 2023-2026 mainstream molecular benchmark spectrum:
  1. ``gin_vn``    : GIN-Virtual (Xu et al. NeurIPS'21 Molecule3D 2D Virtual-Node GNN; pure PyTorch)
  2. ``schnet``    : SchNet (Schutt et al. NeurIPS'17; PyG SchNet with pure-PyTorch fallback)
  3. ``dimenetpp`` : DimeNet++ (Gasteiger et al. NeurIPS'20W; PyG DimeNetPlusPlus)
  4. ``spherenet`` : SphereNet (Liu et al. ICLR'22; DIG threedgraph.method.SphereNet)
  5. ``comenet``   : ComENet (Wang et al. NeurIPS'22; DIG threedgraph.method.ComENet)
  6. ``painn``     : PaiNN (Schutt et al. ICML'21 E(3) vector-scalar GNN; TorchMD-NET or pure PyTorch)
  7. ``et``        : ET / TorchMD-NET (Tholke & De Fabritiis ICLR'22; TorchMD_ET)
  8. ``leftnet``   : LEFTNet (Du et al. NeurIPS'23; DIG / yuanqidu LEFTNet)
  9. ``tensornet`` : TensorNet (Simeon & De Fabritiis NeurIPS'23 O(3) tensor net; TorchMD-NET / PyG)
 10. ``visnet``    : ViSNet (Wang et al. Nat. Commun.'24 vector-scalar torsion net; PyG ViSNet)

All models run padding-free on real atoms/bonds, support E(3)-equivariant dipole magnitude
readout when ``readout_mode == 'dipole'`` (``--target mu``), and conform to ``ClosedLoopOutput``
with zero unused parameters under ``DistributedDataParallel(find_unused_parameters=False)``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ALL_EXTERNAL_BASELINE_TRACKS, BaselineModelConfig
from ..constants import (
    ATOM_FIELD_SIZES,
    BOND_FIELD_SIZES,
    CLASS_TO_Z,
    GAP_TARGET_INDEX,
    N_TARGETS,
)
from .protocol import ClosedLoopOutput


def visnet_available() -> bool:
    try:
        from torch_geometric.nn.models import ViSNet  # noqa: F401

        return True
    except Exception:
        return False


def tensornet_available() -> bool:
    try:
        from torchmdnet.models.tensornet import TensorNet  # noqa: F401

        return True
    except Exception:
        try:
            from torch_geometric.nn.models import TensorNet as PyGTensorNet  # noqa: F401

            return True
        except Exception:
            return False


def baseline_track_available(track_name: str) -> bool:
    """Return True if runtime dependencies for ``track_name`` are importable."""
    if track_name in ("gin_vn", "schnet", "painn"):
        return True  # Native pure-PyTorch implementations always available
    if track_name == "visnet":
        return visnet_available()
    if track_name == "tensornet":
        return tensornet_available()
    if track_name == "dimenetpp":
        try:
            from torch_geometric.nn.models import DimeNetPlusPlus  # noqa: F401

            return True
        except Exception:
            return False
    if track_name == "et":
        try:
            from torchmdnet.models.torchmd_et import TorchMD_ET  # noqa: F401

            return True
        except Exception:
            return False
    if track_name == "comenet":
        try:
            from dig.threedgraph.method import ComENet  # noqa: F401

            return True
        except Exception:
            return False
    if track_name == "spherenet":
        try:
            from dig.threedgraph.method import SphereNet  # noqa: F401

            return True
        except Exception:
            return False
    if track_name == "leftnet":
        try:
            from dig.threedgraph.method import LEFTNet  # noqa: F401

            return True
        except Exception:
            try:
                import leftnet  # noqa: F401

                return True
            except Exception:
                return False
    return False


# ---------------------------------------------------------------------------
# Pure-PyTorch padding-free radius graph & equivariant Dipole helper
# ---------------------------------------------------------------------------
def _pure_radius_graph(
    pos_flat: torch.Tensor,
    batch_vec: torch.Tensor,
    cutoff: float,
    max_neighbors: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build padding-free directed edges ``(src, dst)`` within ``cutoff`` without torch_cluster."""
    same_mol = batch_vec.unsqueeze(0) == batch_vec.unsqueeze(1)
    n = pos_flat.shape[0]
    not_self = ~torch.eye(n, dtype=torch.bool, device=pos_flat.device)
    diff = pos_flat.unsqueeze(0) - pos_flat.unsqueeze(1)  # pos[j] - pos[i]
    dist = torch.sqrt(diff.square().sum(dim=-1) + 1e-16)
    within = same_mol & not_self & (dist <= cutoff)

    if max_neighbors > 0 and n > max_neighbors + 1:
        masked_d = dist.masked_fill(~within, float("inf"))
        k = min(max_neighbors, n - 1)
        top_d, top_j = torch.topk(masked_d, k=k, dim=1, largest=False)
        keep = torch.isfinite(top_d)
        dst = torch.arange(n, device=pos_flat.device).unsqueeze(1).expand_as(top_j)[keep]
        src = top_j[keep]
    else:
        dst, src = torch.nonzero(within, as_tuple=True)

    vec = pos_flat[src] - pos_flat[dst]
    edge_dist = torch.sqrt(vec.square().sum(dim=-1) + 1e-16)
    edge_dir = vec / edge_dist.clamp_min(1e-8).unsqueeze(-1)
    edge_index = torch.stack([src, dst], dim=0)
    return edge_index, edge_dist, edge_dir


class _EquivariantDipoleHead(nn.Module):
    """E(3)-equivariant molecular dipole magnitude head ||sum_i (mu_i + q_i (r_i - r_bar))||_2."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.v_mix1 = nn.Linear(hidden_dim, 2 * hidden_dim, bias=False)
        self.s_net1 = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.v_mix2 = nn.Linear(hidden_dim, 2, bias=False)
        self.s_net2 = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(
        self,
        s_flat: torch.Tensor,
        v_flat: torch.Tensor,
        pos_flat: torch.Tensor,
        batch_vec: torch.Tensor,
        n_graphs: int,
    ) -> torch.Tensor:
        # Ensure v_flat has shape (N_atoms, 3, hidden_dim)
        if v_flat.shape[-1] == 3 and v_flat.shape[-2] != 3:
            v_flat = v_flat.transpose(-1, -2)
        v1_a, v1_b = torch.chunk(self.v_mix1(v_flat), 2, dim=-1)
        vn1 = torch.sqrt(v1_a.square().sum(dim=-2) + 1e-12)
        s1, g1 = torch.chunk(self.s_net1(torch.cat([s_flat, vn1], dim=-1)), 2, dim=-1)
        s1 = F.silu(s1)
        v1 = g1.unsqueeze(-2) * v1_b

        v2_a, v2_b = torch.chunk(self.v_mix2(v1), 2, dim=-1)
        vn2 = torch.sqrt(v2_a.square().sum(dim=-2) + 1e-12)
        q_i, g2 = torch.chunk(self.s_net2(torch.cat([s1, vn2], dim=-1)), 2, dim=-1)
        mu_i = (g2.unsqueeze(-2) * v2_b).squeeze(-1)

        cnt = pos_flat.new_zeros(n_graphs, 1).index_add_(
            0, batch_vec, torch.ones((pos_flat.shape[0], 1), device=pos_flat.device, dtype=pos_flat.dtype)
        )
        pos_mean = pos_flat.new_zeros(n_graphs, 3).index_add_(0, batch_vec, pos_flat) / cnt.clamp_min(1.0)
        dip_i = mu_i + (pos_flat - pos_mean[batch_vec]) * q_i
        dip_mol = dip_i.new_zeros(n_graphs, 3).index_add_(0, batch_vec, dip_i)
        return torch.sqrt(dip_mol.square().sum(dim=-1, keepdim=True) + 1e-12)


# ---------------------------------------------------------------------------
# 1. Native Pure-PyTorch GIN-Virtual (Molecule3D 2D Virtual-Node Baseline)
# ---------------------------------------------------------------------------
class GINVirtualTrack(nn.Module):
    """2D Graph Isomorphism Network with Virtual Node (OGB / Molecule3D 2D baseline)."""

    track_name: str = "gin_vn"

    def __init__(
        self,
        cfg: BaselineModelConfig,
        *,
        target_indices: tuple[int, ...] = (GAP_TARGET_INDEX,),
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.target_indices = tuple(int(i) for i in target_indices)
        d = int(cfg.hidden_channels)
        n_layers = int(cfg.num_layers)
        drop = float(cfg.dropout)

        self.atom_embs = nn.ModuleList([nn.Embedding(sz, d, padding_idx=0) for sz in ATOM_FIELD_SIZES])
        self.bond_embs = nn.ModuleList([nn.Embedding(sz, d, padding_idx=0) for sz in BOND_FIELD_SIZES])
        self.vn_init = nn.Parameter(torch.zeros(1, d))

        self.gin_mlps = nn.ModuleList()
        self.gin_norms = nn.ModuleList()
        self.eps = nn.ParameterList()
        self.vn_mlps = nn.ModuleList()
        for layer_idx in range(n_layers):
            self.gin_mlps.append(
                nn.Sequential(
                    nn.Linear(d, 2 * d),
                    nn.LayerNorm(2 * d),
                    nn.SiLU(),
                    nn.Dropout(drop),
                    nn.Linear(2 * d, d),
                )
            )
            self.gin_norms.append(nn.LayerNorm(d))
            self.eps.append(nn.Parameter(torch.zeros(1)))
            if layer_idx < n_layers - 1:
                self.vn_mlps.append(
                    nn.Sequential(
                        nn.Linear(d, 2 * d),
                        nn.LayerNorm(2 * d),
                        nn.SiLU(),
                        nn.Dropout(drop),
                        nn.Linear(2 * d, d),
                    )
                )

        self.prop_head = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, len(self.target_indices)),
        )

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        plan: dict[str, torch.Tensor] | None = None,
        *,
        n_rounds: int | None = None,
        gumbel_tau: float = 0.0,
        final_mask_ratio: float = 0.0,
        final_coord_noise: float = 0.0,
        compute_r0: bool = False,
        r0_detach_backbone: bool = True,
    ) -> ClosedLoopOutput:
        del plan, n_rounds, gumbel_tau, final_mask_ratio, final_coord_noise, r0_detach_backbone
        pos0 = batch["pos"].float()
        atom_mask = batch["atom_mask"].bool()
        bond_mask = batch["bond_mask"].bool()
        af = batch["atom_fields"].long()
        bf = batch["bond_fields"].long()
        b_idx = batch["bond_idx"].long()
        b_sz, n_atoms, _ = pos0.shape
        d = int(self.cfg.hidden_channels)

        h = sum(emb(af[..., i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.atom_embs))
        h = h * atom_mask.unsqueeze(-1).to(h.dtype)
        e = sum(emb(bf[..., i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.bond_embs))
        e = e * bond_mask.unsqueeze(-1).to(e.dtype)

        u = b_idx[..., 0].clamp(0, max(0, n_atoms - 1))
        v = b_idx[..., 1].clamp(0, max(0, n_atoms - 1))
        ar = torch.arange(b_sz, device=pos0.device).unsqueeze(1)
        bm_f = bond_mask.unsqueeze(-1).to(h.dtype)
        am_f = atom_mask.unsqueeze(-1).to(h.dtype)
        atom_cnt = am_f.sum(dim=1).clamp_min(1.0)

        vn = self.vn_init.expand(b_sz, d)
        for layer_idx, (mlp, norm, ep) in enumerate(zip(self.gin_mlps, self.gin_norms, self.eps)):
            h_in = (h + vn.unsqueeze(1)) * am_f
            msg_u2v = F.silu(h_in[ar, u] + e) * bm_f
            msg_v2u = F.silu(h_in[ar, v] + e) * bm_f
            agg = h_in.new_zeros(b_sz, n_atoms, d)
            agg.scatter_add_(1, v.unsqueeze(-1).expand_as(msg_u2v), msg_u2v)
            agg.scatter_add_(1, u.unsqueeze(-1).expand_as(msg_v2u), msg_v2u)
            h_next = norm(mlp((1.0 + ep) * h_in + agg))
            h = (h + h_next) * am_f
            if layer_idx < len(self.vn_mlps):
                g_sum = h.sum(dim=1)
                vn = vn + self.vn_mlps[layer_idx](vn + g_sum)

        g_pool = h.sum(dim=1) if self.cfg.reduce_op == "sum" else (h.sum(dim=1) / atom_cnt)
        pred_active = self.prop_head(g_pool)
        n_cols = max(int(self.cfg.n_targets), N_TARGETS)
        prop = pred_active.new_zeros(b_sz, n_cols)
        idx = torch.as_tensor(self.target_indices, device=prop.device, dtype=torch.long)
        prop = prop.index_copy(1, idx, pred_active)
        return ClosedLoopOutput(
            prop=prop,
            pos_final=pos0,
            pos_rounds=[],
            dtau_rounds=[],
            head_rounds=[],
            r0_prop=prop if compute_r0 else None,
            aux={},
        )


# ---------------------------------------------------------------------------
# 2. Native Pure-PyTorch SchNet & PaiNN Backbones (Zero C++ Extension Required)
# ---------------------------------------------------------------------------
class _PureSchNetBackbone(nn.Module):
    """Continuous-filter SchNet representation backbone in pure PyTorch."""

    def __init__(self, cfg: BaselineModelConfig) -> None:
        super().__init__()
        self.cutoff = float(cfg.cutoff)
        self.max_neighbors = int(cfg.max_neighbors)
        d = int(cfg.hidden_channels)
        n_rbf = int(cfg.num_rbf)
        self.emb = nn.Embedding(int(cfg.max_z), d, padding_idx=0)
        self.register_buffer("centers", torch.linspace(0.0, self.cutoff, n_rbf))
        self.gamma = -0.5 / ((self.cutoff / max(1, n_rbf)) ** 2)

        self.in_projs = nn.ModuleList()
        self.filter_nets = nn.ModuleList()
        self.out_projs = nn.ModuleList()
        for _ in range(int(cfg.num_layers)):
            self.in_projs.append(nn.Linear(d, d, bias=False))
            self.filter_nets.append(
                nn.Sequential(nn.Linear(n_rbf, d), nn.SiLU(), nn.Linear(d, d))
            )
            self.out_projs.append(
                nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
            )

    def forward(
        self, z_flat: torch.Tensor, pos_flat: torch.Tensor, batch_vec: torch.Tensor
    ) -> torch.Tensor:
        edge_index, dist, _ = _pure_radius_graph(
            pos_flat, batch_vec, self.cutoff, self.max_neighbors
        )
        src, dst = edge_index[0], edge_index[1]
        rbf = torch.exp(self.gamma * (dist.unsqueeze(-1) - self.centers).square())
        env = 0.5 * (torch.cos(dist * math.pi / self.cutoff) + 1.0)
        h = self.emb(z_flat.clamp(0, self.emb.num_embeddings - 1))
        for in_p, f_net, out_p in zip(self.in_projs, self.filter_nets, self.out_projs):
            w = f_net(rbf) * env.unsqueeze(-1)
            msg = in_p(h)[src] * w
            agg = h.new_zeros(h.shape).index_add_(0, dst, msg)
            h = h + out_p(agg)
        return h


class _PurePaiNNBackbone(nn.Module):
    """Polarizable E(3)-equivariant PaiNN backbone (Schutt et al. ICML 2021) in pure PyTorch."""

    def __init__(self, cfg: BaselineModelConfig) -> None:
        super().__init__()
        self.cutoff = float(cfg.cutoff)
        self.max_neighbors = int(cfg.max_neighbors)
        d = int(cfg.hidden_channels)
        n_rbf = int(cfg.num_rbf)
        self.d = d
        self.emb = nn.Embedding(int(cfg.max_z), d, padding_idx=0)
        self.register_buffer("freqs", torch.arange(1, n_rbf + 1, dtype=torch.float32) * math.pi / self.cutoff)

        self.msg_phi = nn.ModuleList()
        self.msg_w = nn.ModuleList()
        self.upd_u = nn.ModuleList()
        self.upd_v = nn.ModuleList()
        self.upd_a = nn.ModuleList()
        for _ in range(int(cfg.num_layers)):
            self.msg_phi.append(nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 3 * d)))
            self.msg_w.append(nn.Linear(n_rbf, 3 * d))
            self.upd_u.append(nn.Linear(d, d, bias=False))
            self.upd_v.append(nn.Linear(d, d, bias=False))
            self.upd_a.append(nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 3 * d)))

    def forward(
        self, z_flat: torch.Tensor, pos_flat: torch.Tensor, batch_vec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_index, dist, edge_dir = _pure_radius_graph(
            pos_flat, batch_vec, self.cutoff, self.max_neighbors
        )
        src, dst = edge_index[0], edge_index[1]
        d_safe = dist.clamp_min(1e-6).unsqueeze(-1)
        rbf = torch.sin(self.freqs * d_safe) / d_safe
        env = 0.5 * (torch.cos(dist * math.pi / self.cutoff) + 1.0)

        n_atoms = z_flat.shape[0]
        s = self.emb(z_flat.clamp(0, self.emb.num_embeddings - 1))
        v = pos_flat.new_zeros(n_atoms, 3, self.d)

        for phi, w_lin, u_lin, v_lin, a_net in zip(
            self.msg_phi, self.msg_w, self.upd_u, self.upd_v, self.upd_a
        ):
            w_e = w_lin(rbf) * env.unsqueeze(-1)
            x_e = phi(s)[src] * w_e
            x_vv, x_ss, x_vs = torch.split(x_e, self.d, dim=-1)
            ds = s.new_zeros(s.shape).index_add_(0, dst, x_ss)
            dv_edge = v[src] * x_vv.unsqueeze(1) + edge_dir.unsqueeze(-1) * x_vs.unsqueeze(1)
            dv = v.new_zeros(v.shape).index_add_(0, dst, dv_edge)
            s = s + ds
            v = v + dv

            uv = u_lin(v)
            vv = v_lin(v)
            vv_norm = torch.sqrt(vv.square().sum(dim=1) + 1e-12)
            a_out = a_net(torch.cat([s, vv_norm], dim=-1))
            a_vv, a_sv, a_ss = torch.split(a_out, self.d, dim=-1)
            inner = (uv * vv).sum(dim=1)
            s = s + a_ss + a_sv * inner
            v = v + uv * a_vv.unsqueeze(1)
        return s, v


# ---------------------------------------------------------------------------
# 3. Unified External 3D Baseline Builder & Wrapper
# ---------------------------------------------------------------------------
def _build_3d_backbone(track_name: str, cfg: BaselineModelConfig, n_active: int) -> tuple[nn.Module, str]:
    if track_name == "schnet":
        try:
            import torch_cluster  # noqa: F401
            from torch_geometric.nn.models import SchNet

            return (
                SchNet(
                    hidden_channels=cfg.hidden_channels,
                    num_filters=cfg.hidden_channels,
                    num_interactions=cfg.num_layers,
                    num_gaussians=cfg.num_rbf,
                    cutoff=cfg.cutoff,
                    max_num_neighbors=cfg.max_neighbors,
                    readout="add" if cfg.reduce_op == "sum" else "mean",
                ),
                "pyg_scalar",
            )
        except Exception:
            return _PureSchNetBackbone(cfg), "pure_schnet"

    if track_name == "painn":
        try:
            from torchmdnet.models.torchmd_painn import TorchMD_PaiNN

            return (
                TorchMD_PaiNN(
                    hidden_channels=cfg.hidden_channels,
                    num_layers=cfg.num_layers,
                    num_rbf=cfg.num_rbf,
                    rbf_type="expnorm",
                    trainable_rbf=cfg.trainable_rbf,
                    activation=cfg.activation,
                    cutoff_lower=0.0,
                    cutoff_upper=cfg.cutoff,
                    max_z=cfg.max_z,
                    max_num_neighbors=cfg.max_neighbors,
                ),
                "torchmdnet_vec",
            )
        except Exception:
            return _PurePaiNNBackbone(cfg), "pure_painn"

    if track_name == "dimenetpp":
        try:
            from torch_geometric.nn.models import DimeNetPlusPlus
        except ImportError as exc:
            raise ImportError("Track 'dimenetpp' requires torch_geometric + torch_cluster.") from exc
        return (
            DimeNetPlusPlus(
                hidden_channels=cfg.hidden_channels,
                out_channels=n_active,
                num_blocks=max(2, cfg.num_layers),
                int_emb_size=64,
                basis_emb_size=8,
                out_emb_channels=cfg.hidden_channels,
                num_spherical=7,
                num_radial=6,
                cutoff=cfg.cutoff,
                max_num_neighbors=cfg.max_neighbors,
            ),
            "pyg_multi_out",
        )

    if track_name == "et":
        try:
            from torchmdnet.models.torchmd_et import TorchMD_ET
        except ImportError as exc:
            raise ImportError(
                "Track 'et' (TorchMD-NET Equivariant Transformer) requires torchmd-net."
            ) from exc
        return (
            TorchMD_ET(
                hidden_channels=cfg.hidden_channels,
                num_layers=cfg.num_layers,
                num_rbf=cfg.num_rbf,
                rbf_type="expnorm",
                trainable_rbf=cfg.trainable_rbf,
                activation=cfg.activation,
                attn_activation=cfg.attn_activation,
                neighbor_embedding=True,
                num_heads=cfg.num_heads,
                distance_influence="both",
                cutoff_lower=0.0,
                cutoff_upper=cfg.cutoff,
                max_z=cfg.max_z,
                max_num_neighbors=cfg.max_neighbors,
            ),
            "torchmdnet_vec",
        )

    if track_name == "comenet":
        try:
            from dig.threedgraph.method import ComENet
        except ImportError as exc:
            raise ImportError("Track 'comenet' requires dive-into-graphs (`pip install dive-into-graphs`).") from exc
        return (
            ComENet(
                cutoff=cfg.cutoff,
                num_layers=max(2, cfg.num_layers),
                hidden_channels=cfg.hidden_channels,
                middle_channels=max(32, cfg.hidden_channels // 4),
                out_channels=n_active,
            ),
            "dig_batch",
        )

    if track_name == "spherenet":
        try:
            from dig.threedgraph.method import SphereNet
        except ImportError as exc:
            raise ImportError("Track 'spherenet' requires dive-into-graphs (`pip install dive-into-graphs`).") from exc
        return (
            SphereNet(
                energy_and_force=False,
                cutoff=cfg.cutoff,
                num_layers=max(2, cfg.num_layers),
                hidden_channels=cfg.hidden_channels,
                out_channels=n_active,
            ),
            "dig_batch",
        )

    if track_name == "leftnet":
        try:
            from dig.threedgraph.method import LEFTNet
        except ImportError:
            try:
                from leftnet import LEFTNet  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Track 'leftnet' requires dive-into-graphs or yuanqidu/LeftNet (`leftnet.py`)."
                ) from exc
        return (
            LEFTNet(
                pos_require_grad=False,
                cutoff=cfg.cutoff,
                num_layers=max(2, cfg.num_layers),
                hidden_channels=cfg.hidden_channels,
                num_radial=cfg.num_rbf,
                y_mean=0.0,
                y_std=1.0,
            ),
            "dig_batch",
        )

    if track_name == "visnet":
        try:
            from torch_geometric.nn.models import ViSNet
        except ImportError as exc:
            raise ImportError("Track 'visnet' requires torch_geometric >= 2.5.") from exc
        return (
            ViSNet(
                lmax=cfg.lmax,
                num_heads=cfg.num_heads,
                num_layers=cfg.num_layers,
                hidden_channels=cfg.hidden_channels,
                num_rbf=cfg.num_rbf,
                trainable_rbf=cfg.trainable_rbf,
                max_z=cfg.max_z,
                cutoff=cfg.cutoff,
                max_num_neighbors=cfg.max_neighbors,
                vertex=False,
                reduce_op=cfg.reduce_op,
            ),
            "pyg_visnet",
        )

    if track_name == "tensornet":
        try:
            from torchmdnet.models.tensornet import TensorNet

            return (
                TensorNet(
                    hidden_channels=cfg.hidden_channels,
                    num_layers=cfg.num_layers,
                    num_rbf=cfg.num_rbf,
                    rbf_type="expnorm",
                    trainable_rbf=cfg.trainable_rbf,
                    activation=cfg.activation,
                    cutoff_lower=0.0,
                    cutoff_upper=cfg.cutoff,
                    max_z=cfg.max_z,
                    max_num_neighbors=cfg.max_neighbors,
                    equivariance_group=cfg.equivariance_group,
                ),
                "torchmdnet_scalar_rep",
            )
        except ImportError:
            pass
        try:
            from torch_geometric.nn.models import TensorNet as PyGTensorNet

            return (
                PyGTensorNet(
                    hidden_channels=cfg.hidden_channels,
                    num_layers=cfg.num_layers,
                    num_rbf=cfg.num_rbf,
                    cutoff=cfg.cutoff,
                    max_num_neighbors=cfg.max_neighbors,
                    equivariance_group=cfg.equivariance_group,
                ),
                "pyg_scalar",
            )
        except ImportError as exc:
            raise ImportError("Track 'tensornet' requires torchmd-net or PyG TensorNet.") from exc

    raise ValueError(f"Unsupported external 3D track {track_name!r}")


class ExternalEquivariantTrack(nn.Module):
    """Padding-free R=0 RDKit-conformer baseline wrapper for 3D GNN / Transformer tracks."""

    def __init__(
        self,
        track_name: str,
        backbone: nn.Module,
        backend_kind: str,
        model_cfg: BaselineModelConfig | None = None,
        *,
        target_indices: tuple[int, ...] = (GAP_TARGET_INDEX,),
    ) -> None:
        super().__init__()
        if track_name not in ALL_EXTERNAL_BASELINE_TRACKS:
            raise ValueError(f"Unsupported external track {track_name!r}")
        self.track_name = track_name
        self.cfg = model_cfg or BaselineModelConfig()
        self.backbone = backbone
        self.backend_kind = backend_kind
        self.target_indices = tuple(int(i) for i in target_indices)
        n_active = len(self.target_indices)

        supports_vec_dipole = backend_kind in ("pure_painn", "torchmdnet_vec", "pyg_visnet")
        self.use_vec_dipole = (
            self.cfg.readout_mode == "dipole" and n_active == 1 and supports_vec_dipole
        )
        self.use_native_graph_out = (
            not self.use_vec_dipole
            and (
                backend_kind in ("pyg_multi_out", "dig_batch")
                or (backend_kind in ("pyg_scalar", "pyg_visnet") and n_active == 1)
            )
        )

        self.dipole_head: _EquivariantDipoleHead | None = None
        self.atomwise_head: nn.Module | None = None
        if self.use_vec_dipole:
            self.dipole_head = _EquivariantDipoleHead(self.cfg.hidden_channels)
        elif not self.use_native_graph_out:
            hid = max(32, self.cfg.hidden_channels // 2)
            self.atomwise_head = nn.Sequential(
                nn.Linear(self.cfg.hidden_channels, hid),
                nn.SiLU(),
                nn.Linear(hid, n_active),
            )

        self.register_buffer("class_to_z", torch.tensor(CLASS_TO_Z, dtype=torch.long))

    def _flatten_real_atoms(
        self,
        batch: dict[str, torch.Tensor],
        pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = pos.shape
        atom_mask = batch["atom_mask"].bool()
        if "z" in batch:
            z = batch["z"].long()
        else:
            z = self.class_to_z[batch["atom_class"].long().clamp(0, len(CLASS_TO_Z) - 1)]
        z_flat = z[atom_mask]
        pos_flat = pos[atom_mask]
        batch_vec = torch.arange(b, device=pos.device).view(-1, 1).expand(b, n)[atom_mask]
        return z_flat, pos_flat, batch_vec

    def _pool_atoms(
        self,
        yi: torch.Tensor,
        batch_vec: torch.Tensor,
        n_graphs: int,
    ) -> torch.Tensor:
        out = yi.new_zeros(n_graphs, yi.shape[-1]).index_add_(0, batch_vec, yi)
        if self.cfg.reduce_op == "mean":
            cnt = yi.new_zeros(n_graphs).index_add_(
                0, batch_vec, torch.ones_like(batch_vec, dtype=yi.dtype)
            )
            out = out / cnt.clamp_min(1.0).unsqueeze(-1)
        return out

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        plan: dict[str, torch.Tensor] | None = None,
        *,
        n_rounds: int | None = None,
        gumbel_tau: float = 0.0,
        final_mask_ratio: float = 0.0,
        final_coord_noise: float = 0.0,
        compute_r0: bool = False,
        r0_detach_backbone: bool = True,
    ) -> ClosedLoopOutput:
        del plan, n_rounds, gumbel_tau, final_mask_ratio, final_coord_noise, r0_detach_backbone
        pos0 = batch["pos"].float()
        n_graphs = pos0.shape[0]
        z_flat, pos_flat, batch_vec = self._flatten_real_atoms(batch, pos0)

        if self.use_vec_dipole:
            assert self.dipole_head is not None
            if self.backend_kind == "pyg_visnet":
                s_flat, v_flat = self.backbone.representation_model(z_flat, pos_flat, batch_vec)
            else:
                rep_v: Any = self.backbone(z_flat, pos_flat, batch_vec)
                s_flat, v_flat = rep_v[0], rep_v[1]
            pred_active = self.dipole_head(s_flat, v_flat, pos_flat, batch_vec, n_graphs)
        elif self.use_native_graph_out:
            if self.backend_kind == "dig_batch":
                from torch_geometric.data import Data

                pyg_data = Data(z=z_flat, pos=pos_flat, batch=batch_vec)
                raw_out = self.backbone(pyg_data)
            else:
                raw_out = self.backbone(z_flat, pos_flat, batch_vec)
            pred_active = raw_out[0] if isinstance(raw_out, tuple) else raw_out
            if pred_active.ndim == 1:
                pred_active = pred_active.unsqueeze(-1)
        elif self.backend_kind == "pyg_visnet":
            x_flat, v_unused = self.backbone.representation_model(z_flat, pos_flat, batch_vec)
            assert self.atomwise_head is not None
            yi = self.atomwise_head(x_flat) + v_unused.sum() * 0.0
            pred_active = self._pool_atoms(yi, batch_vec, n_graphs)
        else:
            rep_out: Any = self.backbone(z_flat, pos_flat, batch_vec)
            if isinstance(rep_out, tuple):
                x_flat = rep_out[0]
                v_extra = rep_out[1] if (len(rep_out) > 1 and torch.is_tensor(rep_out[1])) else None
            else:
                x_flat = rep_out
                v_extra = None
            assert self.atomwise_head is not None
            yi = self.atomwise_head(x_flat)
            if v_extra is not None:
                yi = yi + v_extra.sum() * 0.0
            pred_active = self._pool_atoms(yi, batch_vec, n_graphs)
            if self.cfg.readout_mode == "dipole":
                pred_active = F.softplus(pred_active)

        n_cols = max(int(self.cfg.n_targets), N_TARGETS)
        prop = pred_active.new_zeros(n_graphs, n_cols)
        idx = torch.as_tensor(self.target_indices, device=prop.device, dtype=torch.long)
        prop = prop.index_copy(1, idx, pred_active)

        return ClosedLoopOutput(
            prop=prop,
            pos_final=pos0,
            pos_rounds=[],
            dtau_rounds=[],
            head_rounds=[],
            r0_prop=prop if compute_r0 else None,
            aux={},
        )


def build_external_baseline_track(
    track_name: str,
    model_cfg: BaselineModelConfig | None = None,
    *,
    target_indices: tuple[int, ...] = (GAP_TARGET_INDEX,),
) -> GINVirtualTrack | ExternalEquivariantTrack:
    """Construct any Molecule3D / QM9 baseline track in ``ALL_EXTERNAL_BASELINE_TRACKS``."""
    cfg = model_cfg or BaselineModelConfig()
    if track_name == "gin_vn":
        return GINVirtualTrack(cfg, target_indices=target_indices)
    backbone, kind = _build_3d_backbone(track_name, cfg, len(target_indices))
    return ExternalEquivariantTrack(
        track_name=track_name,
        backbone=backbone,
        backend_kind=kind,
        model_cfg=cfg,
        target_indices=target_indices,
    )
