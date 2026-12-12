"""Exponential moving average (EMA) weights and learning-rate schedules."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from ..config import TrainConfig


class WarmupPlateauScheduler:
    """Linear step warmup followed by validation-driven ``ReduceLROnPlateau`` (GotenNet schedule).

    Matches ``gotennet.models.goten_model.GotenModel`` (`optimizer_step` linear warmup
    over ``warmup_steps`` + ``ReduceLROnPlateau(factor, patience, min_lr)`` on validation).
    Exposes the same ``step()`` / ``get_last_lr()`` / ``state_dict()`` / ``load_state_dict()``
    interface as ``LambdaLR``, plus ``step_metric(val_score)`` called at evaluation checks.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, cfg: TrainConfig) -> None:
        self.optimizer = optimizer
        self.base_lr = float(cfg.lr)
        self.warmup_steps = max(0, int(cfg.warmup_steps))
        self.step_count = 0
        self._last_lr = [pg["lr"] for pg in optimizer.param_groups]
        self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(cfg.plateau_factor),
            patience=max(1, int(cfg.plateau_patience)),
            min_lr=max(float(cfg.min_lr), float(cfg.min_lr_ratio) * self.base_lr),
        )
        if self.warmup_steps > 0:
            self._apply_warmup_lr(0)

    def _apply_warmup_lr(self, step_idx: int) -> None:
        scale = min(1.0, float(step_idx + 1) / float(max(1, self.warmup_steps)))
        lr_now = self.base_lr * scale
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr_now
        self._last_lr = [lr_now for _ in self.optimizer.param_groups]

    def step(self) -> None:
        self.step_count += 1
        if self.warmup_steps > 0 and self.step_count < self.warmup_steps:
            self._apply_warmup_lr(self.step_count)
        elif self.warmup_steps > 0 and self.step_count == self.warmup_steps:
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.base_lr
            self._last_lr = [pg["lr"] for pg in self.optimizer.param_groups]
        else:
            self._last_lr = [pg["lr"] for pg in self.optimizer.param_groups]

    def step_metric(self, metric_val: float) -> None:
        if self.step_count >= self.warmup_steps and math.isfinite(metric_val):
            self.plateau.step(metric_val)
            self._last_lr = [pg["lr"] for pg in self.optimizer.param_groups]

    def get_last_lr(self) -> list[float]:
        return list(self._last_lr)

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "last_lr": self._last_lr,
            "plateau": self.plateau.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step_count = int(state.get("step_count", 0))
        if "plateau" in state:
            self.plateau.load_state_dict(state["plateau"])
        self._last_lr = list(state.get("last_lr", [pg["lr"] for pg in self.optimizer.param_groups]))


def build_linear_warmup_decay_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
) -> Any:
    """Build step-wise learning-rate scheduler (``linear`` | ``cosine`` | ``plateau``)."""
    mode = getattr(cfg, "lr_schedule", "linear")
    if mode == "plateau":
        return WarmupPlateauScheduler(optimizer, cfg)

    floor_ratio = max(
        float(cfg.min_lr_ratio),
        (float(getattr(cfg, "min_lr", 0.0)) / max(1e-12, float(cfg.lr)))
        if mode == "cosine"
        else float(cfg.min_lr_ratio),
    )

    def _lr_lambda(step: int) -> float:
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        denom = max(1, cfg.total_steps - cfg.warmup_steps)
        progress = min(1.0, max(0.0, (step - cfg.warmup_steps) / denom))
        if mode == "cosine":
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return floor_ratio + (1.0 - floor_ratio) * cosine_decay
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * (1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


class EMA:
    """Exponential moving average of floating-point parameters on the unwrapped model."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float()
            for k, v in model.state_dict().items()
            if v.dtype.is_floating_point
        }
        self._backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow and v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> None:
        """Install EMA weights into ``model``; call ``restore`` afterwards."""
        state = model.state_dict()
        self._backup = {k: v.detach().clone() for k, v in state.items() if k in self.shadow}
        state.update({k: v.to(state[k].dtype) for k, v in self.shadow.items() if k in state})
        model.load_state_dict(state)

    def restore(self, model: nn.Module) -> None:
        if not self._backup:
            return
        state = model.state_dict()
        state.update(self._backup)
        model.load_state_dict(state)
        self._backup = {}

    def merged_model_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Return a standalone model ``state_dict`` merging EMA floats with integer buffers."""
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        state.update({k: v.to(state[k].dtype) for k, v in self.shadow.items() if k in state})
        return state

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(
        self,
        state: dict[str, torch.Tensor],
        device: torch.device | str | None = None,
    ) -> None:
        self.shadow = {
            k: (v.detach().clone().float().to(device) if device is not None else v.detach().clone().float())
            for k, v in state.items()
        }
