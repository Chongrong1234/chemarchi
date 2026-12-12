"""Dual-track closed-loop molecular models (Track A: DeMol, Track B: GotenNet)."""

from __future__ import annotations

from ..config import ALL_EXTERNAL_BASELINE_TRACKS, ExperimentConfig
from .baselines import (
    ExternalEquivariantTrack,
    GINVirtualTrack,
    baseline_track_available,
    build_external_baseline_track,
    tensornet_available,
    visnet_available,
)
from .demol import DeMolTrack, DoubleHelixBlock, MaskedMultiHeadAttention
from .frameworks import (
    ChemFixGNN,
    ChemFixTransformer,
    GNNConformationRefinementFramework,
    TransformerConformationRefinementFramework,
    build_conformation_refinement_framework,
)
from .goten import GotenTrack, build_goten_track, load_goten_backbone, vendor_goten_available
from .lora import LoRALinear, adapter_state_dict, apply_lora, load_adapter, mark_lora_trainable
from .protocol import ClosedLoopOutput, count_parameters, summarize_parameters


def build_track_model(
    cfg: ExperimentConfig,
    *,
    device: str = "cpu",
) -> (
    TransformerConformationRefinementFramework
    | GNNConformationRefinementFramework
    | GINVirtualTrack
    | ExternalEquivariantTrack
):
    """Build ChemFix-Transformer, ChemFix-GNN, or any mainstream baseline track."""
    if cfg.train.track in ("demol", "goten"):
        return build_conformation_refinement_framework(cfg, device=device)
    if cfg.train.track in ALL_EXTERNAL_BASELINE_TRACKS:
        return build_external_baseline_track(
            cfg.train.track,
            cfg.baseline,
            target_indices=cfg.loss.target_indices,
        )
    raise ValueError(f"Unsupported track {cfg.train.track!r}")


__all__ = [
    "ChemFixGNN",
    "ChemFixTransformer",
    "ClosedLoopOutput",
    "DeMolTrack",
    "DoubleHelixBlock",
    "ExternalEquivariantTrack",
    "GINVirtualTrack",
    "GNNConformationRefinementFramework",
    "GotenTrack",
    "LoRALinear",
    "MaskedMultiHeadAttention",
    "TransformerConformationRefinementFramework",
    "adapter_state_dict",
    "apply_lora",
    "baseline_track_available",
    "build_conformation_refinement_framework",
    "build_external_baseline_track",
    "build_goten_track",
    "build_track_model",
    "count_parameters",
    "load_adapter",
    "load_goten_backbone",
    "mark_lora_trainable",
    "summarize_parameters",
    "tensornet_available",
    "vendor_goten_available",
    "visnet_available",
]
