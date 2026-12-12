"""Data conversion, validation, calibration, and PyTorch dataset utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .cache_io import (
    close_mmap_dict,
    load_cache_arrays,
    load_external_split,
    load_plan_arrays,
    make_goten_qm9_split,
    make_scaffold_split,
    make_split,
    read_cache_row,
    read_plan_row,
    resolve_dataset_split,
    write_cache,
    write_plans,
)
from .calibration import (
    audit_anchor_distance_vs_tau,
    calibrate_basins_from_jsonl,
    calibrate_basins_from_plans,
)
from .convert import (
    VALID_RDKIT_CONFORMER_MODES,
    backfill_cache_targets,
    build_plan_from_record,
    convert_pairs_to_cache,
)
from .leakage import (
    CacheLeakageReport,
    audit_cache_leakage,
    audit_raw_data_and_cross_leakage,
    build_qm9_raw_to_goten_map,
    canonicalize_constitution_smiles,
    compute_wl_topology_hash,
    disambiguate_multishard_indices,
    load_qm9_uncharacterized_0based,
    resolve_qm9_goten_zero_leakage_split,
)
from .rmd17 import (
    RMD17_MOLECULES,
    RMD17Bundle,
    load_rmd17_npz,
    write_synthetic_rmd17_npz,
)
from .smiles_eval import (
    convert_smiles_split_to_cache,
    embed_demol_single_rdkit_conformer_on_mol,
    generate_rdkit_best_of_k_conformer,
    generate_rdkit_demol_conformer,
)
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
    "CacheLeakageReport",
    "DistributedEvalSampler",
    "PairsDataset",
    "RMD17Bundle",
    "RMD17_MOLECULES",
    "VALID_RDKIT_CONFORMER_MODES",
    "ValidationReport",
    "audit_anchor_distance_vs_tau",
    "audit_cache_leakage",
    "audit_raw_data_and_cross_leakage",
    "backfill_cache_targets",
    "build_pairs_loaders",
    "build_plan_from_record",
    "build_qm9_raw_to_goten_map",
    "calibrate_basins_from_jsonl",
    "calibrate_basins_from_plans",
    "canonicalize_constitution_smiles",
    "close_mmap_dict",
    "collate_molecules",
    "collate_pairs",
    "collate_plans",
    "compute_wl_topology_hash",
    "convert_pairs_to_cache",
    "convert_smiles_split_to_cache",
    "cycling_loader",
    "disambiguate_multishard_indices",
    "embed_demol_single_rdkit_conformer_on_mol",
    "generate_rdkit_best_of_k_conformer",
    "generate_rdkit_demol_conformer",
    "load_cache_arrays",
    "load_external_split",
    "load_plan_arrays",
    "load_qm9_uncharacterized_0based",
    "load_rmd17_npz",
    "make_goten_qm9_split",
    "make_scaffold_split",
    "make_split",
    "read_cache_row",
    "read_plan_row",
    "resolve_dataset_split",
    "resolve_qm9_goten_zero_leakage_split",
    "validate_pairs_cache",
    "write_cache",
    "write_plans",
    "write_synthetic_rmd17_npz",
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
