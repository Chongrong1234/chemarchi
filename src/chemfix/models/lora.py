"""Parameter-efficient LoRA adapters for downstream fine-tuning."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

DEFAULT_LORA_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "fc1",
    "fc2",
)


class LoRALinear(nn.Module):
    """Low-rank bypass around a frozen ``nn.Linear``: ``y = W x + (alpha / r) B A x``."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / rank
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_drop: nn.Module = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (self.lora_drop(x) @ self.lora_A.t()) @ self.lora_B.t()
        return out + delta * self.scaling


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_suffixes: tuple[str, ...] = DEFAULT_LORA_SUFFIXES,
) -> int:
    """Replace matching ``nn.Linear`` submodules with ``LoRALinear``; return count."""
    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name.rsplit(".", 1)[-1] not in target_suffixes:
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        replacements.append((parent, child, module))
    for parent, child, linear in replacements:
        setattr(parent, child, LoRALinear(linear, rank=rank, alpha=alpha, dropout=dropout))
    return len(replacements)


def mark_lora_trainable(
    model: nn.Module,
    *,
    train_embeddings: bool = True,
    train_heads: tuple[str, ...] = ("prop_head", "refine_head"),
) -> dict[str, int]:
    """Freeze backbone and unfreeze LoRA adapters, designated heads, and optional embeddings."""
    for p in model.parameters():
        p.requires_grad_(False)
    counts = {"lora": 0, "heads": 0, "embeddings": 0}
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)
            counts["lora"] += p.numel()
        elif any(name.startswith(h) for h in train_heads):
            p.requires_grad_(True)
            counts["heads"] += p.numel()
        elif train_embeddings and (
            name.startswith("atom_emb")
            or name.startswith("bond_emb")
            or name.startswith("backbone.A_na")
        ):
            p.requires_grad_(True)
            counts["embeddings"] += p.numel()
    counts["total"] = sum(counts.values())
    return counts


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only LoRA adapter parameters."""
    return {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}


def load_adapter(model: nn.Module, state: dict[str, Any]) -> None:
    """Load matching LoRA adapter tensors into ``model``."""
    own = model.state_dict()
    kept = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(kept, strict=False)
