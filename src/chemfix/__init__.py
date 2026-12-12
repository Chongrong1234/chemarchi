"""chemfix: Dual-track closed-loop 3D molecular conformation refinement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DeMolModelConfig",
    "ExperimentConfig",
    "GotenModelConfig",
    "LossConfig",
    "RefineConfig",
    "TrainConfig",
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
