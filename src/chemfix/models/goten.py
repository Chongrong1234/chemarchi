"""Track B: GotenNet E(3)-equivariant closed-loop conformation refinement track."""

from __future__ import annotations

import os
import sys
from typing import Any

import torch
import torch.nn as nn

from ..config import GotenModelConfig, RefineConfig
from ..constants import CLASS_TO_Z, N_PLANE_TYPES
from ..geometry.head import BasinRefineHead, ContinuousRefineHead
from ..geometry.ic_features import atom_ic_features, atom_ic_width
from ..geometry.ops import batch_torsion_cossin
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

    Note: always instantiates ``GotenNet`` (not ``GotenNetWrapper``) so that
    ``backbone(z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic)`` matches
    the closed-loop edge & internal-coordinate recomputation signature.
    """
    GotenNet, _, CosineCutoff = _import_gotennet_classes()
    n_ic = atom_ic_width(cfg.n_ic_rbf)

    if cfg.pretrained_ckpt:
        backbone = GotenNet.load_from_checkpoint(
            cfg.pretrained_ckpt,
            device=device,
            strict=False,
            n_ic_feats=n_ic,
            cutoff_fn=CosineCutoff(cutoff=cfg.cutoff),
        )
        return backbone

    return GotenNet(
        n_atom_basis=cfg.n_atom_basis,
        n_interactions=cfg.n_interactions,
        n_rbf=cfg.n_rbf,
        cutoff_fn=CosineCutoff(cutoff=cfg.cutoff),
        num_heads=cfg.num_heads,
        attn_dropout=cfg.attn_dropout,
        lmax=cfg.lmax,
        n_ic_feats=n_ic,
    )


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

        # Invariant compression of steerable features X: spherical norm -> MLP -> d
        self.x_inv = nn.Sequential(
            nn.Linear(equi_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.has_refine = bool(self.refine_cfg.enabled and self.refine_cfg.n_rounds > 0)
        if self.has_refine:
            if self.refine_cfg.head_type == "basin":
                self.refine_head: nn.Module = BasinRefineHead(
                    d_endpoint=2 * d,
                    hidden_dim=self.refine_cfg.hidden_dim,
                    n_classes=self.refine_cfg.n_classes,
                    n_types=N_PLANE_TYPES,
                    delta_limit_deg=self.refine_cfg.delta_limit_deg,
                    step_limit_deg=self.refine_cfg.step_limit_deg,
                )
            else:
                self.refine_head = ContinuousRefineHead(
                    d_endpoint=2 * d,
                    hidden_dim=self.refine_cfg.hidden_dim,
                    step_limit_deg=self.refine_cfg.step_limit_deg,
                )

        self.prop_head = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Linear(d, self.cfg.n_targets),
        )

        _, Distance, _ = _import_gotennet_classes()
        self.distance = Distance(
            float(backbone.cutoff),
            max_num_neighbors=self.cfg.max_neighbors,
            loop=True,
        )
        self.register_buffer("class_to_z", torch.tensor(CLASS_TO_Z, dtype=torch.long))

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
    ) -> torch.Tensor:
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
        xi_flat: torch.Tensor,
        batch_vec: torch.Tensor,
        n_graphs: int,
        *,
        detach_backbone: bool = False,
    ) -> torch.Tensor:
        if detach_backbone:
            h_flat = h_flat.detach()
            xi_flat = xi_flat.detach()
        graph_repr = torch.cat(
            [
                self._mean_pool(h_flat, batch_vec, n_graphs),
                self._mean_pool(xi_flat, batch_vec, n_graphs),
            ],
            dim=-1,
        )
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
            xi0 = self.x_inv(X0.norm(dim=-1))
            r0_prop = self._readout_prop(
                h0, xi0, batch_vec, n_graphs, detach_backbone=r0_detach_backbone
            )

        pos_rounds: list[torch.Tensor] = []
        dtau_rounds: list[torch.Tensor] = []
        head_rounds: list[dict[str, torch.Tensor]] = []

        quads = plan["quads"].long()
        quad_mask = plan["quad_mask"].bool()
        ar = torch.arange(n_graphs, device=pos.device).unsqueeze(1)

        for r in range(rounds):
            edge_index, edge_diff, edge_vec = self.distance(pos_flat, batch_vec)
            ic = self._ic_flat(pos, batch, plan, atom_mask)
            h_flat, X_flat = self.backbone(z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic)
            xi_flat = self.x_inv(X_flat.norm(dim=-1))

            g_dense = self._unpool_dense(torch.cat([h_flat, xi_flat], dim=-1), atom_mask)
            gq = torch.cat(
                [g_dense[ar, quads[..., corner].clamp_min(0)] for corner in range(4)],
                dim=-1,
            )
            if rcfg.head_type == "basin":
                with torch.no_grad():
                    cos_t, sin_t = batch_torsion_cossin(pos, quads)
                dtau, head_info = self.refine_head(
                    gq,
                    cos_t,
                    sin_t,
                    plan["quad_type"].long(),
                    plan.get("quad_ring"),
                    gumbel_tau=gumbel_tau,
                    unit_mask=quad_mask,
                )
            else:
                dtau, head_info = self.refine_head(gq, unit_mask=quad_mask)

            dtau = dtau.float()
            pos = apply_torsion_surgery(pos, plan, dtau, atom_mask)
            pos_flat = pos[atom_mask]
            pos_rounds.append(pos)
            dtau_rounds.append(dtau)
            head_rounds.append(head_info)

            if rcfg.detach_inter_rounds and r < rounds - 1:
                pos = pos.detach()
                pos_flat = pos_flat.detach()

        edge_index, edge_diff, edge_vec = self.distance(pos_flat, batch_vec)
        ic_final = self._ic_flat(pos, batch, plan, atom_mask)
        h_final, X_final = self.backbone(
            z_flat, edge_index, edge_diff, edge_vec, ic_feats=ic_final
        )
        xi_final = self.x_inv(X_final.norm(dim=-1))
        prop = self._readout_prop(h_final, xi_final, batch_vec, n_graphs, detach_backbone=False)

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
