"""Track B: GotenNet E(3)-equivariant closed-loop conformation refinement track."""

from __future__ import annotations

import os
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import GotenModelConfig, RefineConfig
from ..constants import ATOMIC_MASSES_BY_Z, CLASS_TO_Z, N_PLANE_TYPES, TARGET_NAMES
from ..geometry.head import (
    BasinRefineHead,
    CartesianRefineHead,
    ContinuousRefineHead,
    active_plane_unit_mask,
)
from ..geometry.ic_features import atom_ic_features, atom_ic_width
from ..geometry.ops import angle_wrap, batch_torsion_cossin
from ..geometry.surgery import apply_torsion_surgery
from .protocol import ClosedLoopOutput


def _resolve_vendor_gotennet_path() -> str:
    """Locate ``vendor/gotennet`` relative to the repository root or environment."""
    env_dir = os.environ.get("CHEMFIX_GOTENNET_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    # src/chemfix/models/goten.py -> repo_root/vendor/gotennet
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    return os.path.join(repo_root, "vendor", "gotennet")


def vendor_goten_available() -> bool:
    """Return True if ``torch_geometric``, ``e3nn``, and ``vendor/gotennet`` are importable."""
    vendor_dir = _resolve_vendor_gotennet_path()
    if vendor_dir not in sys.path and os.path.isdir(vendor_dir):
        sys.path.insert(0, vendor_dir)
    try:
        import e3nn  # noqa: F401
        import torch_geometric  # noqa: F401
        from gotennet.models.representation.gotennet import GotenNet  # noqa: F401

        return True
    except Exception:
        return False


def _import_gotennet_classes() -> tuple[Any, Any, Any]:
    vendor_dir = _resolve_vendor_gotennet_path()
    if vendor_dir not in sys.path and os.path.isdir(vendor_dir):
        sys.path.insert(0, vendor_dir)
    try:
        import torch_geometric  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Track B (GotenTrack) requires torch_geometric and e3nn. "
            "Install via: pip install -e '.[goten]'"
        ) from exc
    from gotennet.models.components.layers import CosineCutoff, Distance
    from gotennet.models.representation.gotennet import GotenNet

    return GotenNet, Distance, CosineCutoff


def load_goten_backbone(
    cfg: GotenModelConfig,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Instantiate or warm-start the inner ``GotenNet`` representation backbone.

    Note: always instantiates ``GotenNet`` (not the outer wrapper) so that
    ``backbone(z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic)`` matches
    the closed-loop edge & internal-coordinate recomputation signature.
    """
    GotenNet, _, CosineCutoff = _import_gotennet_classes()
    n_ic = atom_ic_width(cfg.n_ic_rbf) if cfg.use_atom_ic_feats else 0

    if cfg.pretrained_ckpt:
        ckpt_path = cfg.pretrained_ckpt
        if not os.path.exists(ckpt_path):
            from gotennet.utils.file import download_checkpoint

            ckpt_path = download_checkpoint(ckpt_path)
        backbone = GotenNet.load_from_checkpoint(
            ckpt_path,
            device=device,
            strict=False,
            n_ic_feats=n_ic,
            cutoff_fn=CosineCutoff(cutoff=cfg.cutoff),
        )
        return backbone

    return GotenNet(
        n_atom_basis=cfg.n_atom_basis,
        n_interactions=cfg.n_interactions,
        radial_basis=cfg.radial_basis,
        n_rbf=cfg.n_rbf,
        cutoff_fn=CosineCutoff(cutoff=cfg.cutoff),
        num_heads=cfg.num_heads,
        attn_dropout=cfg.attn_dropout,
        edge_updates=cfg.edge_updates,
        scale_edge=cfg.scale_edge,
        lmax=cfg.lmax,
        aggr=cfg.aggr,
        sep_htr=cfg.sep_htr,
        sep_dir=cfg.sep_dir,
        sep_tensor=cfg.sep_tensor,
        layernorm=cfg.layernorm,
        steerable_norm=cfg.steerable_norm,
        edge_ln=cfg.edge_ln,
        n_ic_feats=n_ic,
    )


class _PureGatedEquivariantBlock(nn.Module):
    """Pure-PyTorch E(3) gated equivariant block matching GotenNet ``Dipole`` readout."""

    def __init__(self, n_sin: int, n_vin: int, n_sout: int, n_vout: int, n_hidden: int) -> None:
        super().__init__()
        self.n_sout = n_sout
        self.n_vout = n_vout
        self.mix_vectors = nn.Linear(n_vin, 2 * n_vout, bias=False)
        self.scalar_net = nn.Sequential(
            nn.Linear(n_sin + n_vout, n_hidden),
            nn.SiLU(),
            nn.Linear(n_hidden, n_sout + n_vout),
        )

    def forward(
        self,
        scalars: torch.Tensor,
        vectors: torch.Tensor,
        *,
        sact: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vmix = self.mix_vectors(vectors)
        vec_v, vec_w = torch.split(vmix, self.n_vout, dim=-1)
        vec_vn = torch.sqrt(vec_v.square().sum(dim=-2) + 1e-12)
        x = self.scalar_net(torch.cat([scalars, vec_vn], dim=-1))
        s_out, gate = torch.split(x, [self.n_sout, self.n_vout], dim=-1)
        v_out = gate.unsqueeze(-2) * vec_w
        if sact:
            s_out = F.silu(s_out)
        return s_out, v_out


class GotenTrack(nn.Module):
    """Track B: GotenNet E(3)-equivariant closed-loop conformation refinement track."""

    track_name: str = "goten"

    def __init__(
        self,
        backbone: nn.Module,
        model_cfg: GotenModelConfig | None = None,
        refine_cfg: RefineConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = model_cfg or GotenModelConfig()
        self.refine_cfg = refine_cfg or RefineConfig()
        self.backbone = backbone

        d = int(backbone.n_atom_basis)
        lmax = getattr(backbone, "lmax", None)
        if lmax is None:
            lmax = backbone.sphere.l
        equi_dim = ((int(lmax) + 1) ** 2) - 1

        self.use_equiv = bool(self.cfg.use_equivariant_readout)
        if self.use_equiv:
            # Invariant compression of steerable features X: spherical norm -> MLP -> d
            self.x_inv: nn.Module | None = nn.Sequential(
                nn.Linear(equi_dim, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
            atom_feat_dim = 2 * d
        else:
            # Exact upstream GotenModel scalar readout signature (0 unused parameters under DDP)
            self.x_inv = None
            atom_feat_dim = d

        self.has_refine = bool(self.refine_cfg.enabled and self.refine_cfg.n_rounds > 0)
        if self.has_refine:
            if self.refine_cfg.head_type == "basin":
                self.refine_head: nn.Module = BasinRefineHead(
                    d_endpoint=atom_feat_dim,
                    hidden_dim=self.refine_cfg.hidden_dim,
                    n_classes=self.refine_cfg.n_classes,
                    n_types=N_PLANE_TYPES,
                    delta_limit_deg=self.refine_cfg.delta_limit_deg,
                    step_limit_deg=self.refine_cfg.step_limit_deg,
                    forward_mode=self.refine_cfg.forward_mode,
                    use_stay_slot=self.refine_cfg.use_stay_slot,
                    use_mag_offset=self.refine_cfg.use_mag_offset,
                )
            elif self.refine_cfg.head_type == "cont":
                self.refine_head = ContinuousRefineHead(
                    d_endpoint=atom_feat_dim,
                    hidden_dim=self.refine_cfg.hidden_dim,
                    step_limit_deg=self.refine_cfg.step_limit_deg,
                    n_types=N_PLANE_TYPES,
                )
            else:
                self.refine_head = CartesianRefineHead(
                    d_atom=atom_feat_dim,
                    hidden_dim=self.refine_cfg.hidden_dim,
                    step_limit_angstrom=self.refine_cfg.cartesian_step_limit,
                )

        out_hid = int(self.cfg.output_hidden_dim) if self.cfg.output_hidden_dim > 0 else d
        self.mu_col = TARGET_NAMES.index("mu")
        self.r2_col = TARGET_NAMES.index("r2")
        if self.cfg.readout_mode == "dipole":
            self.dipole_eq1: _PureGatedEquivariantBlock | None = _PureGatedEquivariantBlock(
                d, d, out_hid, out_hid, out_hid
            )
            self.dipole_eq2: _PureGatedEquivariantBlock | None = _PureGatedEquivariantBlock(
                out_hid, out_hid, 1, 1, out_hid
            )
            self.prop_head: nn.Module | None = None
        elif self.cfg.readout_mode == "electronic_spatial_extent":
            self.dipole_eq1 = None
            self.dipole_eq2 = None
            self.prop_head = nn.Sequential(
                nn.Linear(atom_feat_dim, out_hid),
                nn.SiLU(),
                nn.Linear(out_hid, 1),
            )
        else:
            self.dipole_eq1 = None
            self.dipole_eq2 = None
            self.prop_head = nn.Sequential(
                nn.Linear(atom_feat_dim, out_hid),
                nn.SiLU(),
                nn.Linear(out_hid, self.cfg.n_targets),
            )

        _, Distance, _ = _import_gotennet_classes()
        self.distance = Distance(
            float(backbone.cutoff),
            max_num_neighbors=self.cfg.max_neighbors,
            loop=True,
        )
        self.register_buffer("class_to_z", torch.tensor(CLASS_TO_Z, dtype=torch.long))
        self.register_buffer(
            "atomic_masses", torch.tensor(ATOMIC_MASSES_BY_Z, dtype=torch.float32)
        )

    def _flatten_real_atoms(
        self,
        batch: dict[str, torch.Tensor],
        pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract compact padding-free atom tensors so zero-coord pads create no 0-length edges."""
        b, n, _ = pos.shape
        atom_mask = batch["atom_mask"].bool()
        if "z" in batch:
            z = batch["z"].long()
        else:
            z = self.class_to_z[batch["atom_class"].long().clamp(0, len(CLASS_TO_Z) - 1)]
        z_flat = z[atom_mask]
        pos_flat = pos[atom_mask]
        batch_vec = torch.arange(b, device=pos.device).view(-1, 1).expand(b, n)[atom_mask]
        return z_flat, pos_flat, batch_vec, atom_mask

    def _ic_flat(
        self,
        pos: torch.Tensor,
        batch: dict[str, torch.Tensor],
        plan: dict[str, torch.Tensor],
        atom_mask: torch.Tensor,
    ) -> torch.Tensor | None:
        if not self.cfg.use_atom_ic_feats or getattr(self.backbone, "n_ic_feats", 0) <= 0:
            return None
        ic = atom_ic_features(
            pos,
            batch["bond_idx"].long(),
            batch["bond_mask"].bool(),
            atom_mask,
            quads=plan.get("quads"),
            quad_mask=plan.get("quad_mask"),
            n_rbf=self.cfg.n_ic_rbf,
        )
        return ic[atom_mask]

    def _compress_x(self, X_flat: torch.Tensor) -> torch.Tensor | None:
        if self.x_inv is None:
            return None
        return self.x_inv(X_flat.norm(dim=-1))

    @staticmethod
    def _join_atom_feat(h_flat: torch.Tensor, xi_flat: torch.Tensor | None) -> torch.Tensor:
        return h_flat if xi_flat is None else torch.cat([h_flat, xi_flat], dim=-1)

    @staticmethod
    def _sum_pool(x_flat: torch.Tensor, batch_vec: torch.Tensor, n_graphs: int) -> torch.Tensor:
        d = x_flat.shape[-1]
        return x_flat.new_zeros(n_graphs, d).index_add_(0, batch_vec, x_flat)

    @staticmethod
    def _mean_pool(x_flat: torch.Tensor, batch_vec: torch.Tensor, n_graphs: int) -> torch.Tensor:
        d = x_flat.shape[-1]
        acc = x_flat.new_zeros(n_graphs, d).index_add_(0, batch_vec, x_flat)
        cnt = x_flat.new_zeros(n_graphs).index_add_(
            0, batch_vec, torch.ones_like(batch_vec, dtype=x_flat.dtype)
        )
        return acc / cnt.clamp_min(1.0).unsqueeze(-1)

    @staticmethod
    def _unpool_dense(x_flat: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
        b, n = atom_mask.shape
        out = x_flat.new_zeros(b, n, x_flat.shape[-1])
        out[atom_mask] = x_flat
        return out

    def _readout_prop(
        self,
        h_flat: torch.Tensor,
        xi_flat: torch.Tensor | None,
        batch_vec: torch.Tensor,
        n_graphs: int,
        *,
        X_flat: torch.Tensor | None = None,
        pos_flat: torch.Tensor | None = None,
        z_flat: torch.Tensor | None = None,
        detach_backbone: bool = False,
    ) -> torch.Tensor:
        if detach_backbone:
            h_flat = h_flat.detach()
            if xi_flat is not None:
                xi_flat = xi_flat.detach()
            if X_flat is not None:
                X_flat = X_flat.detach()
            if pos_flat is not None:
                pos_flat = pos_flat.detach()

        if self.cfg.readout_mode == "dipole":
            assert self.dipole_eq1 is not None and self.dipole_eq2 is not None
            assert X_flat is not None and pos_flat is not None
            l1 = X_flat[:, :3, :]
            s1, v1 = self.dipole_eq1(h_flat, l1, sact=True)
            q_i, mu_i = self.dipole_eq2(s1, v1, sact=False)
            pos_c = pos_flat - self._mean_pool(pos_flat, batch_vec, n_graphs)[batch_vec]
            dip_vec_i = mu_i.squeeze(-1) + pos_c * q_i
            dip_graph = self._sum_pool(dip_vec_i, batch_vec, n_graphs)
            dip_mag = torch.sqrt(dip_graph.square().sum(dim=-1, keepdim=True) + 1e-12)
            # Keep x_inv in autograd graph when enabled so DDP sees zero unused parameters
            if xi_flat is not None:
                dip_mag = dip_mag + xi_flat.sum() * 0.0
            out = dip_mag.new_zeros(n_graphs, self.cfg.n_targets)
            return out.index_copy(1, torch.tensor([self.mu_col], device=out.device), dip_mag)

        atom_feat = self._join_atom_feat(h_flat, xi_flat)
        assert self.prop_head is not None
        if self.cfg.readout_mode == "electronic_spatial_extent":
            assert pos_flat is not None and z_flat is not None
            x_i = self.prop_head(atom_feat)
            z_clamped = z_flat.clamp(0, len(ATOMIC_MASSES_BY_Z) - 1)
            mass = self.atomic_masses[z_clamped].to(pos_flat.dtype).unsqueeze(-1)
            com = self._sum_pool(mass * pos_flat, batch_vec, n_graphs) / self._sum_pool(
                mass, batch_vec, n_graphs
            ).clamp_min(1e-6)
            r_sq = (pos_flat - com[batch_vec]).square().sum(dim=-1, keepdim=True)
            r2_val = self._sum_pool(r_sq * x_i, batch_vec, n_graphs)
            out = r2_val.new_zeros(n_graphs, self.cfg.n_targets)
            return out.index_copy(1, torch.tensor([self.r2_col], device=out.device), r2_val)

        if self.cfg.readout_mode == "atomwise":
            # Exact GotenNet Atomwise readout: per-atom SchnetMLP -> graph scatter (sum/mean)
            yi = self.prop_head(atom_feat)
            if self.cfg.atomwise_reduce == "sum":
                return self._sum_pool(yi, batch_vec, n_graphs)
            return self._mean_pool(yi, batch_vec, n_graphs)
        graph_repr = self._mean_pool(atom_feat, batch_vec, n_graphs)
        return self.prop_head(graph_repr)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        plan: dict[str, torch.Tensor],
        *,
        n_rounds: int | None = None,
        gumbel_tau: float = 0.0,
        final_mask_ratio: float = 0.0,
        final_coord_noise: float = 0.0,
        compute_r0: bool = False,
        r0_detach_backbone: bool = True,
    ) -> ClosedLoopOutput:
        """Execute R closed-loop geometry refinement rounds + final property readout."""
        del final_mask_ratio, final_coord_noise  # GotenTrack uses pure property + geometry losses
        rcfg = self.refine_cfg
        rounds = rcfg.n_rounds if n_rounds is None else n_rounds
        if not self.has_refine:
            rounds = 0

        pos0 = batch["pos"].float()
        pos = pos0
        n_graphs = pos.shape[0]
        z_flat, pos_flat, batch_vec, atom_mask = self._flatten_real_atoms(batch, pos)

        r0_prop: torch.Tensor | None = None
        if compute_r0:
            ei0, ed0, ev0 = self.distance(pos_flat, batch_vec)
            ic0 = self._ic_flat(pos0, batch, plan, atom_mask)
            h0, X0 = self.backbone(z_flat, ei0, ed0, ev0, ic_feats=ic0)
            xi0 = self._compress_x(X0)
            r0_prop = self._readout_prop(
                h0,
                xi0,
                batch_vec,
                n_graphs,
                X_flat=X0,
                pos_flat=pos_flat,
                z_flat=z_flat,
                detach_backbone=r0_detach_backbone,
            )

        pos_rounds: list[torch.Tensor] = []
        dtau_rounds: list[torch.Tensor] = []
        head_rounds: list[dict[str, torch.Tensor]] = []

        quads = plan["quads"].long()
        ptype = plan["quad_type"].long()
        active_qm = active_plane_unit_mask(
            plan["quad_mask"].bool(), ptype, rcfg.active_plane_types
        )
        ar = torch.arange(n_graphs, device=pos.device).unsqueeze(1)

        for r in range(rounds):
            edge_index, edge_diff, edge_vec = self.distance(pos_flat, batch_vec)
            ic = self._ic_flat(pos, batch, plan, atom_mask)
            h_flat, X_flat = self.backbone(z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic)
            xi_flat = self._compress_x(X_flat)

            g_dense = self._unpool_dense(self._join_atom_feat(h_flat, xi_flat), atom_mask)
            if rcfg.head_type == "cartesian":
                dpos = self.refine_head(g_dense, atom_mask)
                pos_prev = pos
                pos = pos + dpos.float()
                with torch.no_grad():
                    c0, s0 = batch_torsion_cossin(pos_prev, quads)
                    c1, s1 = batch_torsion_cossin(pos, quads)
                    dtau = angle_wrap(torch.atan2(s1, c1) - torch.atan2(s0, c0))
                    dtau = dtau * plan["quad_mask"].bool().to(dtau.dtype)
                head_info: dict[str, torch.Tensor] = {}
            else:
                gq = torch.cat(
                    [g_dense[ar, quads[..., corner].clamp_min(0)] for corner in range(4)],
                    dim=-1,
                )
                with torch.no_grad():
                    cos_t, sin_t = batch_torsion_cossin(pos, quads)
                if rcfg.head_type == "basin":
                    dtau, head_info = self.refine_head(
                        gq,
                        cos_t,
                        sin_t,
                        ptype,
                        plan.get("quad_ring"),
                        gumbel_tau=gumbel_tau,
                        unit_mask=active_qm,
                    )
                else:
                    dtau, head_info = self.refine_head(
                        gq,
                        cos_t,
                        sin_t,
                        ptype,
                        unit_mask=active_qm,
                    )
                dtau = dtau.float()
                pos = apply_torsion_surgery(
                    pos, plan, dtau, atom_mask, order_mode=rcfg.surgery_order
                )

            pos_flat = pos[atom_mask]
            pos_rounds.append(pos)
            dtau_rounds.append(dtau)
            head_rounds.append(head_info)

            if rcfg.detach_inter_rounds and r < rounds - 1:
                pos = pos.detach()
                pos_flat = pos_flat.detach()

        pos_for_readout = pos.detach() if (rcfg.detach_final_pos and rounds > 0) else pos
        pos_flat_readout = pos_for_readout[atom_mask]
        edge_index, edge_diff, edge_vec = self.distance(pos_flat_readout, batch_vec)
        ic_final = self._ic_flat(pos_for_readout, batch, plan, atom_mask)
        h_final, X_final = self.backbone(
            z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic_final
        )
        xi_final = self._compress_x(X_final)
        prop = self._readout_prop(
            h_final,
            xi_final,
            batch_vec,
            n_graphs,
            X_flat=X_final,
            pos_flat=pos_flat_readout,
            z_flat=z_flat,
            detach_backbone=False,
        )

        return ClosedLoopOutput(
            prop=prop,
            pos_final=pos,
            pos_rounds=pos_rounds,
            dtau_rounds=dtau_rounds,
            head_rounds=head_rounds,
            r0_prop=r0_prop,
            aux={},
        )


def build_goten_track(
    model_cfg: GotenModelConfig | None = None,
    refine_cfg: RefineConfig | None = None,
    *,
    device: str | torch.device = "cpu",
) -> GotenTrack:
    """Construct ``GotenTrack`` (fresh or warm-started from ``model_cfg.pretrained_ckpt``)."""
    cfg = model_cfg or GotenModelConfig()
    backbone = load_goten_backbone(cfg, device=device)
    return GotenTrack(backbone, cfg, refine_cfg)
