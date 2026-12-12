"""Distributed DDP runtime, collectives, seeding, logging, and atomic I/O."""

from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class DistContext:
    """Resolved single-process or multi-GPU/multi-node DDP execution context."""

    ddp: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    backend: str = "none"

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch PRNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "cuda") -> torch.device:
    """Resolve ``requested`` device gracefully when CUDA is unavailable."""
    if requested in ("cuda", "gpu", "auto") or requested.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(requested if requested.startswith("cuda:") else "cuda")
        if requested.startswith("cuda"):
            print("[warn] CUDA requested but unavailable -> falling back to CPU", file=sys.stderr)
        return torch.device("cpu")
    return torch.device(requested)


def resolve_dist_env() -> tuple[int, int, int]:
    """Read ``(rank, local_rank, world_size)`` from ``torchrun`` or SLURM environment."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank % max(1, torch.cuda.device_count() or 1))))
        return rank, local_rank, world_size

    if "SLURM_PROCID" in os.environ and "SLURM_NTASKS" in os.environ:
        world_size = int(os.environ["SLURM_NTASKS"])
        if world_size > 1:
            rank = int(os.environ["SLURM_PROCID"])
            local_rank = int(
                os.environ.get(
                    "SLURM_LOCALID",
                    str(rank % max(1, torch.cuda.device_count() or 1)),
                )
            )
            os.environ.setdefault("RANK", str(rank))
            os.environ.setdefault("LOCAL_RANK", str(local_rank))
            os.environ.setdefault("WORLD_SIZE", str(world_size))
            os.environ.setdefault("MASTER_PORT", "29573")
            return rank, local_rank, world_size

    return 0, 0, 1


def init_distributed(requested_device: str = "cuda", timeout_minutes: int = 30) -> DistContext:
    """Initialize DDP process group if launched under ``torchrun`` or multi-task SLURM."""
    rank, local_rank, world_size = resolve_dist_env()
    ddp = world_size > 1

    if not ddp:
        return DistContext(
            ddp=False,
            rank=0,
            local_rank=0,
            world_size=1,
            device=resolve_device(requested_device),
            backend="none",
        )

    import torch.distributed as dist

    use_nccl = (
        torch.cuda.is_available()
        and dist.is_nccl_available()
        and requested_device != "cpu"
    )
    backend = "nccl" if use_nccl else "gloo"

    if use_nccl:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if not dist.is_initialized():
        init_kwargs: dict[str, Any] = {
            "backend": backend,
            "timeout": timedelta(minutes=timeout_minutes),
        }
        # Pass explicit device_id for NCCL on PyTorch >= 2.3 to avoid barrier hang warnings
        if use_nccl:
            try:
                dist.init_process_group(device_id=device, **init_kwargs)
            except TypeError:
                dist.init_process_group(**init_kwargs)
        else:
            dist.init_process_group(**init_kwargs)

    return DistContext(
        ddp=True,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        backend=backend,
    )


def dist_barrier(ctx: DistContext) -> None:
    """Synchronize all DDP ranks safely (no-op in single-process mode)."""
    if not ctx.ddp:
        return
    import torch.distributed as dist

    if not dist.is_initialized():
        return
    if ctx.backend == "nccl" and ctx.device.type == "cuda":
        dist.barrier(device_ids=[ctx.local_rank])
    else:
        dist.barrier()


def all_reduce_sum(tensor: torch.Tensor, ctx: DistContext) -> torch.Tensor:
    """In-place sum-reduce ``tensor`` across all DDP ranks (no-op if ``world_size == 1``)."""
    if not ctx.ddp:
        return tensor
    import torch.distributed as dist

    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def broadcast_object(obj: Any, ctx: DistContext, src: int = 0) -> Any:
    """Broadcast an arbitrary picklable Python object from ``src`` to all ranks."""
    if not ctx.ddp:
        return obj
    import torch.distributed as dist

    if not dist.is_initialized():
        return obj
    box = [obj if ctx.rank == src else None]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def cleanup_distributed(ctx: DistContext) -> None:
    """Destroy process group without blocking on barrier during exception unwind."""
    if not ctx.ddp:
        return
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()


def describe_environment(device: torch.device, ctx: DistContext | None = None) -> dict[str, Any]:
    """Collect runtime hardware, distributed topology, and software metadata."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if ctx is not None:
        info["ddp"] = ctx.ddp
        info["world_size"] = ctx.world_size
        info["backend"] = ctx.backend
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        info["gpu"] = torch.cuda.get_device_name(idx)
        info["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(idx).total_memory / 1e9, 2
        )
    return info


class RankZeroLogger:
    """Tee log messages to stdout and ``out_dir/train.log`` on rank 0 only."""

    def __init__(self, out_dir: str, filename: str = "train.log", enabled: bool = True) -> None:
        self.enabled = enabled
        self._handle = None
        if enabled:
            os.makedirs(out_dir, exist_ok=True)
            self._handle = open(os.path.join(out_dir, filename), "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        if not self.enabled:
            return
        print(msg, flush=True)
        if self._handle is not None:
            self._handle.write(msg + "\n")
            self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def atomic_torch_save(payload: Any, path: str) -> None:
    """Atomically write a PyTorch checkpoint via a temporary file rename."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def write_json(path: str, data: Any) -> None:
    """Atomically write formatted UTF-8 JSON to ``path``."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp_path, path)
