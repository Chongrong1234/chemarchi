"""chemfix: Dual-track closed-loop 3D molecular conformation refinement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ChemFixGNN",
    "ChemFixTransformer",
    "DeMolModelConfig",
    "ExperimentConfig",
    "GNNConformationRefinementFramework",
    "GotenModelConfig",
    "LossConfig",
    "RefineConfig",
    "TrainConfig",
    "TransformerConformationRefinementFramework",
    "build_conformation_refinement_framework",
]

if TYPE_CHECKING:
    from .config import (
        DeMolModelConfig,
        ExperimentConfig,
        GotenModelConfig,
        LossConfig,
        RefineConfig,
        TrainConfig,
    )
    from .models.frameworks import (
        ChemFixGNN,
        ChemFixTransformer,
        GNNConformationRefinementFramework,
        TransformerConformationRefinementFramework,
        build_conformation_refinement_framework,
    )


def __getattr__(name: str) -> Any:
    if name in {
        "DeMolModelConfig",
        "ExperimentConfig",
        "GotenModelConfig",
        "LossConfig",
        "RefineConfig",
        "TrainConfig",
    }:
        from . import config

        return getattr(config, name)
    if name in {
        "ChemFixGNN",
        "ChemFixTransformer",
        "GNNConformationRefinementFramework",
        "TransformerConformationRefinementFramework",
        "build_conformation_refinement_framework",
    }:
        from .models import frameworks

        return getattr(frameworks, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
