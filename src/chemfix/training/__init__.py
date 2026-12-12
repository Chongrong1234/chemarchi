"""Unified training engine, objectives, EMA, and distributed utilities."""

from __future__ import annotations

from .dist import (
    DistContext,
    RankZeroLogger,
    all_reduce_sum,
    atomic_torch_save,
    broadcast_object,
    cleanup_distributed,
    describe_environment,
    dist_barrier,
    init_distributed,
    resolve_device,
    resolve_dist_env,
    set_seed,
    write_json,
)
from .ema import EMA, build_linear_warmup_decay_scheduler
from .losses import (
    MultiTaskLoss,
    TargetStandardizer,
    compute_geometry_supervision_loss,
    compute_plane_tau_error_sums,
    reconstruct_target_tau_rad,
)
from .trainer import ClosedLoopTrainer

__all__ = [
    "ClosedLoopTrainer",
    "DistContext",
    "EMA",
    "MultiTaskLoss",
    "RankZeroLogger",
    "TargetStandardizer",
    "all_reduce_sum",
    "atomic_torch_save",
    "broadcast_object",
    "build_linear_warmup_decay_scheduler",
    "cleanup_distributed",
    "compute_geometry_supervision_loss",
    "compute_plane_tau_error_sums",
    "describe_environment",
    "dist_barrier",
    "init_distributed",
    "reconstruct_target_tau_rad",
    "resolve_device",
    "resolve_dist_env",
    "set_seed",
    "write_json",
]
