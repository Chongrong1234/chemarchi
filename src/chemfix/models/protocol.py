"""Unified output contract and factory utilities for closed-loop molecular tracks."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class ClosedLoopOutput:
    """Standardized output of an R-round closed-loop molecular track."""

    prop: torch.Tensor
    pos_final: torch.Tensor
    pos_rounds: list[torch.Tensor] = field(default_factory=list)
    dtau_rounds: list[torch.Tensor] = field(default_factory=list)
    head_rounds: list[dict[str, torch.Tensor]] = field(default_factory=list)
    r0_prop: torch.Tensor | None = None
    aux: dict[str, torch.Tensor] = field(default_factory=dict)


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count total (or trainable-only) parameters in ``module``."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def summarize_parameters(module: nn.Module) -> dict[str, object]:
    """Group parameter counts by top-level submodule name."""
    groups: dict[str, int] = {}
    for name, param in module.named_parameters():
        top = name.split(".", 1)[0]
        groups[top] = groups.get(top, 0) + param.numel()
    return {
        "total": count_parameters(module, trainable_only=False),
        "trainable": count_parameters(module, trainable_only=True),
        "by_component": dict(sorted(groups.items(), key=lambda kv: -kv[1])),
    }
