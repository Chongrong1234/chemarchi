"""Paradigm-level Closed-Loop Molecular Conformation Refinement Frameworks.

Packages ChemFix's differentiable internal-coordinate basin-attractor SO(3) surgery
engine into two first-class architectural frameworks covering the two dominant
3D molecular representation paradigms:

1. ``GNNConformationRefinementFramework`` (``ChemFixGNN``):
   Graph-Neural-Network Conformation Refinement Framework — couples local message-passing
   E(3)-equivariant geometric tensor graph convolutions with atom-level internal-coordinate
   injection, steerable spherical-tensor readout compression, and R-round BFS topological
   Rodrigues torsion/ring-puckering basin surgery.

2. ``TransformerConformationRefinementFramework`` (``ChemFixTransformer``):
   Transformer Conformation Refinement Framework — couples global atom-bond dual-graph
   self/cross-attention with chiral-aware (cos tau, sin tau) structural bias, bond-level
   internal-coordinate injection, central-bond representation fusion in the dual basin
   head, and R-round BFS topological Rodrigues torsion/ring-puckering basin surgery.
"""

from __future__ import annotations

import torch

from ..config import DeMolModelConfig, ExperimentConfig, GotenModelConfig, RefineConfig
from .demol import DeMolTrack
from .goten import GotenTrack, load_goten_backbone


class GNNConformationRefinementFramework(GotenTrack):
    """Graph-Neural-Network Closed-Loop Conformation Refinement Framework (``ChemFix-GNN``)."""

    framework_name: str = "ChemFix-GNN"
    framework_paradigm: str = "GNN Conformation Refinement Framework"

    @classmethod
    def from_config(
        cls,
        model_cfg: GotenModelConfig | None = None,
        refine_cfg: RefineConfig | None = None,
        *,
        device: str | torch.device = "cpu",
    ) -> GNNConformationRefinementFramework:
        cfg = model_cfg or GotenModelConfig()
        backbone = load_goten_backbone(cfg, device=device)
        return cls(backbone, cfg, refine_cfg)


class TransformerConformationRefinementFramework(DeMolTrack):
    """Molecular-Transformer Closed-Loop Conformation Refinement Framework (``ChemFix-Transformer``)."""

    framework_name: str = "ChemFix-Transformer"
    framework_paradigm: str = "Transformer Conformation Refinement Framework"

    @classmethod
    def from_config(
        cls,
        model_cfg: DeMolModelConfig | None = None,
        refine_cfg: RefineConfig | None = None,
    ) -> TransformerConformationRefinementFramework:
        return cls(model_cfg or DeMolModelConfig(), refine_cfg or RefineConfig())


# Short canonical paper aliases
ChemFixGNN = GNNConformationRefinementFramework
ChemFixTransformer = TransformerConformationRefinementFramework


def build_conformation_refinement_framework(
    cfg: ExperimentConfig,
    *,
    device: str | torch.device = "cpu",
) -> GNNConformationRefinementFramework | TransformerConformationRefinementFramework:
    """Instantiate either ``ChemFix-GNN`` or ``ChemFix-Transformer`` from ``ExperimentConfig``."""
    if cfg.train.track == "goten":
        return GNNConformationRefinementFramework.from_config(
            cfg.goten, cfg.refine, device=device
        )
    if cfg.train.track == "demol":
        return TransformerConformationRefinementFramework.from_config(
            cfg.demol, cfg.refine
        )
    raise ValueError(
        f"Expected 'chemfix_gnn'/'goten' or 'chemfix_transformer'/'demol', got {cfg.train.track!r}"
    )


__all__ = [
    "ChemFixGNN",
    "ChemFixTransformer",
    "GNNConformationRefinementFramework",
    "TransformerConformationRefinementFramework",
    "build_conformation_refinement_framework",
]
