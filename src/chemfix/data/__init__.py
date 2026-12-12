"""Data conversion, validation, calibration, and PyTorch dataset utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .cache_io import (
    close_mmap_dict,
    load_cache_arrays,
    load_plan_arrays,
    make_split,
    read_cache_row,
    read_plan_row,
    write_cache,
    write_plans,
)
from .calibration import (
    audit_anchor_distance_vs_tau,
    calibrate_basins_from_jsonl,
    calibrate_basins_from_plans,
)
from .convert import build_plan_from_record, convert_pairs_to_cache
from .validator import ValidationReport, validate_pairs_cache

if TYPE_CHECKING:
    from .dataset import (
        DistributedEvalSampler,
        PairsDataset,
        build_pairs_loaders,
        collate_molecules,
        collate_pairs,
        collate_plans,
        cycling_loader,
    )

__all__ = [
    "DistributedEvalSampler",
    "PairsDataset",
    "ValidationReport",
    "audit_anchor_distance_vs_tau",
    "build_pairs_loaders",
    "build_plan_from_record",
    "calibrate_basins_from_jsonl",
    "calibrate_basins_from_plans",
    "close_mmap_dict",
    "collate_molecules",
    "collate_pairs",
    "collate_plans",
    "convert_pairs_to_cache",
    "cycling_loader",
    "load_cache_arrays",
    "load_plan_arrays",
    "make_split",
    "read_cache_row",
    "read_plan_row",
    "validate_pairs_cache",
    "write_cache",
    "write_plans",
]


def __getattr__(name: str) -> Any:
    if name in {
        "DistributedEvalSampler",
        "PairsDataset",
        "build_pairs_loaders",
        "collate_molecules",
        "collate_pairs",
        "collate_plans",
        "cycling_loader",
    }:
        from . import dataset

        return getattr(dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
