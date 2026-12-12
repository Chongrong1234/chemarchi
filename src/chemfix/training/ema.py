"""Exponential moving average (EMA) weights and learning-rate schedules."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import TrainConfig


def build_linear_warmup_decay_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by linear decay to ``min_lr_ratio * lr``."""

    def _lr_lambda(step: int) -> float:
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        denom = max(1, cfg.total_steps - cfg.warmup_steps)
        progress = min(1.0, max(0.0, (step - cfg.warmup_steps) / denom))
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
