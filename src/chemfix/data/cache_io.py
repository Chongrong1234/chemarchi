"""Memory-mapped binary cache and surgery plan I/O (zero PyTorch dependency)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..chem.features import MolFeatures
from ..constants import (
    CACHE_ARRAYS,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_SIZE,
    N_TARGETS,
    PLAN_ARRAYS,
)


def make_split(
    n_molecules: int,
    seed: int = 42,
    n_val: int = DEFAULT_VAL_SIZE,
    n_test: int = DEFAULT_TEST_SIZE,
) -> np.ndarray:
    """Assign molecules to train (0), val (1), and test (2) splits."""
    split = np.zeros(n_molecules, dtype=np.int8)
    if n_molecules <= 0 or (n_val + n_test) >= n_molecules:
        return split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_molecules)
    split[perm[:n_val]] = 1
    split[perm[n_val : n_val + n_test]] = 2
    return split


def write_cache(rows: Sequence[Mapping[str, Any]], out_dir: str) -> dict[str, Any]:
    """Write molecular features and targets to a memory-mappable ``.npy`` directory."""
    os.makedirs(out_dir, exist_ok=True)
    acc: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "z",
            "atom_class",
            "atom_fields",
            "pos",
            "bond_pairs",
            "bond_fields",
            "bond_class",
            "spd",
            "spd_line",
            "line_shared",
        )
    }
    targets_list: list[np.ndarray] = []
    index_list: list[int] = []
    offs: dict[str, list[int]] = {
        k: [0] for k in ("atom", "bond", "spd", "spd_line", "line")
    }

    for row in rows:
        feats: MolFeatures = row["feats"]
        n = int(feats.z.shape[0])
        m = int(feats.bond_pairs.shape[0])
        acc["z"].append(feats.z.astype(np.int16))
        acc["atom_class"].append(feats.atom_class.astype(np.int8))
        acc["atom_fields"].append(feats.atom_fields.astype(np.int8))
        acc["pos"].append(feats.pos.astype(np.float32))
        acc["bond_pairs"].append(feats.bond_pairs.astype(np.int16))
        acc["bond_fields"].append(feats.bond_fields.astype(np.int8))
        acc["bond_class"].append(feats.bond_class.astype(np.int8))
        acc["spd"].append(feats.spd.astype(np.int8).ravel())
        acc["spd_line"].append(feats.spd_line.astype(np.int8).ravel())
        acc["line_shared"].append(feats.line_shared.astype(np.int16).ravel())
        targets_list.append(np.asarray(row["targets"], dtype=np.float32))
        index_list.append(int(row["index"]))
        offs["atom"].append(offs["atom"][-1] + n)
        offs["bond"].append(offs["bond"][-1] + m)
        offs["spd"].append(offs["spd"][-1] + n * n)
        mm = m * m
        offs["spd_line"].append(offs["spd_line"][-1] + mm)
        offs["line"].append(offs["line"][-1] + mm)

    def _cat(key: str, empty_shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        return np.concatenate(acc[key]) if acc[key] else np.zeros(empty_shape, dtype=dtype)

    arrays: dict[str, np.ndarray] = {
        "z": _cat("z", (0,), np.int16),
        "atom_class": _cat("atom_class", (0,), np.int8),
        "atom_fields": _cat("atom_fields", (0, 7), np.int8),
        "pos": _cat("pos", (0, 3), np.float32),
        "atom_offsets": np.asarray(offs["atom"], dtype=np.int64),
        "bond_pairs": _cat("bond_pairs", (0, 2), np.int16),
        "bond_fields": _cat("bond_fields", (0, 5), np.int8),
        "bond_class": _cat("bond_class", (0,), np.int8),
        "bond_offsets": np.asarray(offs["bond"], dtype=np.int64),
        "spd": _cat("spd", (0,), np.int8),
        "spd_offsets": np.asarray(offs["spd"], dtype=np.int64),
        "spd_line": _cat("spd_line", (0,), np.int8),
        "spd_line_offsets": np.asarray(offs["spd_line"], dtype=np.int64),
        "line_shared": _cat("line_shared", (0,), np.int16),
        "line_shared_offsets": np.asarray(offs["line"], dtype=np.int64),
        "targets": (
            np.stack(targets_list)
            if targets_list
            else np.zeros((0, N_TARGETS), dtype=np.float32)
        ),
        "index": np.asarray(index_list, dtype=np.int64),
    }

    for name, arr in arrays.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)

    stats = {
        "n_molecules": len(index_list),
        "n_atoms": int(arrays["atom_offsets"][-1]),
        "n_bonds": int(arrays["bond_offsets"][-1]),
        "max_atoms": int(np.diff(arrays["atom_offsets"]).max()) if index_list else 0,
        "max_bonds": int(np.diff(arrays["bond_offsets"]).max()) if index_list else 0,
    }
    with open(os.path.join(out_dir, "cache_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def write_plans(rows: Sequence[Mapping[str, Any]], out_dir: str) -> None:
    """Write ragged torsion/plane surgery plans to a memory-mappable ``.npy`` directory."""
    os.makedirs(out_dir, exist_ok=True)
    n_atoms = np.asarray([int(r["feats"].z.shape[0]) for r in rows], dtype=np.int32)
    q_atoms: list[np.ndarray] = []
    q_sub: list[np.ndarray] = []
    q_off: list[int] = [0]
    q_suboff: list[int] = [0]
    meta: dict[str, list[np.ndarray]] = {
        k: [] for k in ("quad_type", "quad_basin", "quad_delta", "quad_ring", "quad_depth")
    }

    for row in rows:
        plan = row["plan"]
        quads = np.asarray(plan["quad_atoms"], dtype=np.int32).reshape(-1, 4)
        subs = np.asarray(plan["quad_sub"], dtype=bool)
        q = int(quads.shape[0])
        q_atoms.append(quads)
        q_sub.append(subs.ravel())
        q_off.append(q_off[-1] + q)
        q_suboff.append(q_suboff[-1] + int(subs.size))
        meta["quad_type"].append(np.asarray(plan["quad_type"], dtype=np.int8))
        meta["quad_basin"].append(np.asarray(plan["quad_basin"], dtype=np.int8))
        meta["quad_delta"].append(np.asarray(plan["quad_delta"], dtype=np.float32))
        meta["quad_ring"].append(np.asarray(plan["quad_ring"], dtype=np.int8))
        meta["quad_depth"].append(np.asarray(plan["quad_depth"], dtype=np.int16))

    def _cat(lst: list[np.ndarray], empty_shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        return np.concatenate(lst) if lst else np.zeros(empty_shape, dtype=dtype)

    arrays: dict[str, np.ndarray] = {
        "n_atoms": n_atoms,
        "quad_atoms": _cat(q_atoms, (0, 4), np.int32),
        "quad_offsets": np.asarray(q_off, dtype=np.int64),
        "quad_suboffsets": np.asarray(q_suboff, dtype=np.int64),
        "quad_sub": _cat(q_sub, (0,), bool),
        "quad_type": _cat(meta["quad_type"], (0,), np.int8),
        "quad_basin": _cat(meta["quad_basin"], (0,), np.int8),
        "quad_delta": _cat(meta["quad_delta"], (0,), np.float32),
        "quad_ring": _cat(meta["quad_ring"], (0,), np.int8),
        "quad_depth": _cat(meta["quad_depth"], (0,), np.int16),
    }
    for name, arr in arrays.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)


def load_cache_arrays(cache_dir: str) -> dict[str, np.ndarray]:
    """Memory-map all required cache arrays from ``cache_dir``."""
    missing = [
        name for name in CACHE_ARRAYS if not os.path.exists(os.path.join(cache_dir, f"{name}.npy"))
    ]
    if missing:
        raise FileNotFoundError(f"Incomplete cache directory {cache_dir!r}, missing: {missing}")
    arrays = {
        name: np.load(os.path.join(cache_dir, f"{name}.npy"), mmap_mode="r")
        for name in CACHE_ARRAYS
    }
    split_path = os.path.join(cache_dir, "split.npy")
    if os.path.exists(split_path):
        arrays["split"] = np.load(split_path, mmap_mode="r")
    return arrays


def load_plan_arrays(plan_dir: str) -> dict[str, np.ndarray]:
    """Memory-map all required surgery plan arrays from ``plan_dir``."""
    missing = [
        name for name in PLAN_ARRAYS if not os.path.exists(os.path.join(plan_dir, f"{name}.npy"))
    ]
    if missing:
        raise FileNotFoundError(f"Incomplete plan directory {plan_dir!r}, missing: {missing}")
    return {
        name: np.load(os.path.join(plan_dir, f"{name}.npy"), mmap_mode="r")
        for name in PLAN_ARRAYS
    }


def read_cache_row(arrays: Mapping[str, np.ndarray], row: int) -> dict[str, Any]:
    """Slice ragged molecule features for ``row`` out of memory-mapped cache arrays."""
    a0, a1 = int(arrays["atom_offsets"][row]), int(arrays["atom_offsets"][row + 1])
    b0, b1 = int(arrays["bond_offsets"][row]), int(arrays["bond_offsets"][row + 1])
    s0, s1 = int(arrays["spd_offsets"][row]), int(arrays["spd_offsets"][row + 1])
    sl0, sl1 = int(arrays["spd_line_offsets"][row]), int(arrays["spd_line_offsets"][row + 1])
    ls0, ls1 = int(arrays["line_shared_offsets"][row]), int(arrays["line_shared_offsets"][row + 1])

    n = a1 - a0
    m = b1 - b0
    return {
        "index": int(arrays["index"][row]),
        "n": n,
        "m": m,
        "z": np.asarray(arrays["z"][a0:a1], dtype=np.int64),
        "atom_class": np.asarray(arrays["atom_class"][a0:a1], dtype=np.int64),
        "atom_fields": np.asarray(arrays["atom_fields"][a0:a1], dtype=np.int64),
        "pos": np.asarray(arrays["pos"][a0:a1], dtype=np.float32),
        "bond_pairs": np.asarray(arrays["bond_pairs"][b0:b1], dtype=np.int64).reshape(m, 2),
        "bond_fields": np.asarray(arrays["bond_fields"][b0:b1], dtype=np.int64).reshape(m, 5),
        "bond_class": np.asarray(arrays["bond_class"][b0:b1], dtype=np.int64),
        "spd": np.asarray(arrays["spd"][s0:s1], dtype=np.int64).reshape(n, n),
        "spd_line": np.asarray(arrays["spd_line"][sl0:sl1], dtype=np.int64).reshape(m, m),
        "line_shared": np.asarray(arrays["line_shared"][ls0:ls1], dtype=np.int64).reshape(m, m),
        "targets": np.asarray(arrays["targets"][row], dtype=np.float32),
    }


def read_plan_row(arrays: Mapping[str, np.ndarray], row: int) -> dict[str, Any]:
    """Slice ragged surgery plan for ``row`` out of memory-mapped plan arrays."""
    n = int(arrays["n_atoms"][row])
    o0, o1 = int(arrays["quad_offsets"][row]), int(arrays["quad_offsets"][row + 1])
    s0, s1 = int(arrays["quad_suboffsets"][row]), int(arrays["quad_suboffsets"][row + 1])
    q = o1 - o0
    return {
        "n": n,
        "quad_atoms": np.asarray(arrays["quad_atoms"][o0:o1], dtype=np.int64).reshape(q, 4),
        "quad_sub": np.asarray(arrays["quad_sub"][s0:s1], dtype=bool).reshape(q, n),
        "quad_type": np.asarray(arrays["quad_type"][o0:o1], dtype=np.int64),
        "quad_basin": np.asarray(arrays["quad_basin"][o0:o1], dtype=np.int64),
        "quad_delta": np.asarray(arrays["quad_delta"][o0:o1], dtype=np.float32),
        "quad_ring": np.asarray(arrays["quad_ring"][o0:o1], dtype=np.int64),
        "quad_depth": np.asarray(arrays["quad_depth"][o0:o1], dtype=np.int64),
    }


def close_mmap_dict(arrays: dict[str, np.ndarray]) -> None:
    """Explicitly release underlying mmap file handles."""
    for arr in arrays.values():
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            mm.close()
    arrays.clear()
