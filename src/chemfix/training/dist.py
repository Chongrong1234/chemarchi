"""Distributed DDP setup, deterministic seeding, logging, and atomic I/O."""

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
    """Resolved single-process or ``torchrun`` DDP execution context."""

    ddp: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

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


def init_distributed(requested_device: str = "cuda", timeout_minutes: int = 30) -> DistContext:
    """Initialize process group if launched under ``torchrun`` (``WORLD_SIZE > 1``)."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world_size > 1

    if ddp:
        import torch.distributed as dist

        use_nccl = (
            torch.cuda.is_available()
            and dist.is_nccl_available()
            and requested_device != "cpu"
        )
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl" if use_nccl else "gloo",
                timeout=timedelta(minutes=timeout_minutes),
            )
        if use_nccl:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        device = resolve_device(requested_device)

    return DistContext(
        ddp=ddp,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
    )


def cleanup_distributed(ctx: DistContext) -> None:
    """Destroy process group without blocking on barrier during exception unwind."""
    if not ctx.ddp:
        return
    import torch.distributed as dist

    if dist.is_initialized():
        dist.destroy_process_group()


def describe_environment(device: torch.device) -> dict[str, Any]:
    """Collect runtime hardware and software metadata."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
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
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def write_json(path: str, data: Any) -> None:
    """Write formatted UTF-8 JSON to ``path``."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)
