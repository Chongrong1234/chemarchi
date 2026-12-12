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
    M3D_OFFICIAL_TEST_FRAC,
    M3D_OFFICIAL_VAL_FRAC,
    M3D_SCAFFOLD_TEST_FRAC,
    M3D_SCAFFOLD_VAL_FRAC,
    N_TARGETS,
    PCQ_INTERNAL_VAL_SIZE,
    PLAN_ARRAYS,
    QM9_GOTEN_SEED,
    QM9_TRAIN_SIZE,
    QM9_VAL_SIZE,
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


def make_goten_qm9_split(
    n_molecules: int,
    seed: int = QM9_GOTEN_SEED,
    train_size: int = QM9_TRAIN_SIZE,
    val_size: int = QM9_VAL_SIZE,
) -> np.ndarray:
    """Exact GotenNet / TorchMD-NET / SchNet QM9 split (110k train / 10k val / remainder test).

    Bit-identical to ``gotennet.datamodules.components.utils.train_val_test_split``
    when ``n_molecules == 130_831`` and ``seed == 1``, guaranteeing zero train/test
    data leakage when evaluating or warm-starting official HuggingFace GotenNet weights.
    """
    split = np.zeros(n_molecules, dtype=np.int8)
    if n_molecules <= 0 or (train_size + val_size) >= n_molecules:
        return split
    idxs = np.arange(n_molecules, dtype=np.int64)
    perm = np.random.default_rng(seed).permutation(idxs)
    split[perm[:train_size]] = 0
    split[perm[train_size : train_size + val_size]] = 1
    split[perm[train_size + val_size :]] = 2
    return split


def make_scaffold_split(
    scaffold_keys: Sequence[str],
    seed: int = 42,
    val_frac: float = M3D_SCAFFOLD_VAL_FRAC,
    test_frac: float = M3D_SCAFFOLD_TEST_FRAC,
) -> np.ndarray:
    """Deterministic Bemis-Murcko / topological OOD scaffold split (0=train, 1=val, 2=test).

    Guarantees zero scaffold overlap across train, val, and test splits. Follows the
    Molecule3D / OGB convention of sorting scaffold buckets largest-first (with a
    seeded tie-breaker for equal-sized buckets) and filling train -> val -> test.
    """
    n = len(scaffold_keys)
    split = np.zeros(n, dtype=np.int8)
    if n < 3:
        return split

    buckets: dict[str, list[int]] = {}
    for idx, key in enumerate(scaffold_keys):
        buckets.setdefault(str(key), []).append(idx)

    if len(buckets) < 3:
        # Degenerate case (<3 distinct scaffolds in a tiny synthetic set): fall back to random
        n_val = max(1, int(round(n * val_frac)))
        n_test = max(1, int(round(n * test_frac)))
        return make_split(n, seed=seed, n_val=n_val, n_test=n_test)

    rng = np.random.default_rng(seed)
    unique_keys = sorted(buckets.keys())
    tie_ranks = {k: float(r) for k, r in zip(unique_keys, rng.random(len(unique_keys)))}
    ordered_groups = sorted(
        (buckets[k] for k in unique_keys),
        key=lambda grp: (-len(grp), tie_ranks[str(scaffold_keys[grp[0]])]),
    )

    train_frac = max(0.0, 1.0 - float(val_frac) - float(test_frac))
    train_cutoff = int(round(n * train_frac))
    val_cutoff = int(round(n * float(val_frac)))

    n_train = 0
    n_val = 0
    total_groups = len(ordered_groups)
    for g_idx, grp in enumerate(ordered_groups):
        rem_groups = total_groups - 1 - g_idx
        if (n_train + len(grp) <= train_cutoff or n_train == 0) and rem_groups >= 2:
            for row_i in grp:
                split[row_i] = 0
            n_train += len(grp)
        elif (n_val + len(grp) <= val_cutoff or n_val == 0) and rem_groups >= 1:
            for row_i in grp:
                split[row_i] = 1
            n_val += len(grp)
        else:
            for row_i in grp:
                split[row_i] = 2
    return split


def load_external_split(split_file: str, mol_indices: np.ndarray) -> np.ndarray:
    """Load official train/val/test split assignments from ``.npy``, ``.npz``, or ``.json``."""
    n = int(len(mol_indices))
    if not os.path.isfile(split_file):
        raise FileNotFoundError(f"External split file not found: {split_file}")

    low = split_file.lower()
    if low.endswith(".npy"):
        arr = np.asarray(np.load(split_file), dtype=np.int8)
        if len(arr) == n:
            return arr
        max_idx = int(mol_indices.max()) if n > 0 else -1
        if len(arr) > max_idx >= 0:
            return arr[mol_indices].astype(np.int8)
        raise ValueError(
            f"External split .npy length ({len(arr)}) incompatible with cache size ({n})."
        )

    split_map: Mapping[str, Any]
    if low.endswith(".npz"):
        npz = np.load(split_file, allow_pickle=False)
        split_map = {k: npz[k].tolist() for k in npz.files}
    else:
        with open(split_file, encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, list):
            arr = np.asarray(raw, dtype=np.int8)
            if len(arr) != n:
                raise ValueError(f"JSON split list length ({len(arr)}) != cache size ({n}).")
            return arr
        if not isinstance(raw, Mapping):
            raise ValueError(f"Unsupported JSON split format in {split_file!r}")
        split_map = raw

    id_to_row = {int(mid): row_i for row_i, mid in enumerate(mol_indices.tolist())}
    split = np.zeros(n, dtype=np.int8)
    assigned = 0
    key_aliases = {
        0: ("train", "idx_train", "train_idx"),
        1: ("val", "valid", "validation", "idx_val", "val_idx"),
        2: ("test", "test_dev", "test-dev", "idx_test", "test_idx"),
    }
    for split_id, names in key_aliases.items():
        for name in names:
            if name in split_map:
                for item_id in split_map[name]:
                    idx_int = int(item_id)
                    if idx_int in id_to_row:
                        split[id_to_row[idx_int]] = split_id
                        assigned += 1
                    elif 0 <= idx_int < n:
                        split[idx_int] = split_id
                        assigned += 1
                break
    if assigned == 0 and n > 0:
        raise ValueError(f"External split {split_file!r} matched 0 molecules in cache.")
    return split


def resolve_dataset_split(
    n_molecules: int,
    *,
    split_mode: str = "qm9",
    seed: int = 42,
    mol_indices: np.ndarray | None = None,
    record_splits: Sequence[int | None] | None = None,
    scaffold_keys: Sequence[str] | None = None,
    split_file: str | None = None,
    n_val_override: int | None = None,
    n_test_override: int | None = None,
) -> np.ndarray:
    """Resolve train/val/test ``split.npy`` according to dataset benchmark protocol."""
    mode = split_mode.strip().lower()
    if n_val_override is not None or n_test_override is not None:
        return make_split(
            n_molecules,
            seed=seed,
            n_val=DEFAULT_VAL_SIZE if n_val_override is None else int(n_val_override),
            n_test=DEFAULT_TEST_SIZE if n_test_override is None else int(n_test_override),
        )

    if mode == "auto":
        if split_file:
            mode = "file"
        elif record_splits and all(s is not None for s in record_splits):
            mode = "record"
        else:
            mode = "qm9"

    if mode == "file":
        if not split_file:
            raise ValueError("split_mode='file' requires split_file")
        idx_arr = (
            np.arange(n_molecules, dtype=np.int64)
            if mol_indices is None
            else np.asarray(mol_indices, dtype=np.int64)
        )
        return load_external_split(split_file, idx_arr)

    if mode == "record":
        if not record_splits or any(s is None for s in record_splits):
            raise ValueError("split_mode='record' requires every JSONL record to carry 'split'")
        return np.asarray([int(s) for s in record_splits], dtype=np.int8)  # type: ignore[arg-type]

    if mode in ("scaffold", "m3d_scaffold"):
        if scaffold_keys is None:
            raise ValueError(f"split_mode={mode!r} requires scaffold_keys")
        return make_scaffold_split(scaffold_keys, seed=seed)

    if mode == "qm9_goten":
        if record_splits and all(s is not None for s in record_splits):
            return np.asarray([int(s) for s in record_splits], dtype=np.int8)  # type: ignore[arg-type]
        if split_file:
            idx_arr = (
                np.arange(n_molecules, dtype=np.int64)
                if mol_indices is None
                else np.asarray(mol_indices, dtype=np.int64)
            )
            return load_external_split(split_file, idx_arr)
        eff_seed = QM9_GOTEN_SEED if seed == 42 else seed
        qm9_official_total = 130_831
        qm9_raw_gdb9_total = 133_885
        if (
            mol_indices is not None
            and 100_000 <= n_molecules <= qm9_raw_gdb9_total
            and int(np.min(mol_indices)) >= 0
            and int(np.max(mol_indices)) < qm9_raw_gdb9_total
            and len(np.unique(mol_indices)) == n_molecules
        ):
            if int(np.max(mol_indices)) >= qm9_official_total:
                from .leakage import resolve_qm9_goten_zero_leakage_split

                return resolve_qm9_goten_zero_leakage_split(
                    mol_indices, seed=eff_seed, force_raw_gdb9=True
                )
            ref_split = make_goten_qm9_split(qm9_official_total, seed=eff_seed)
            return ref_split[np.asarray(mol_indices, dtype=np.int64)]
        if n_molecules > (QM9_TRAIN_SIZE + QM9_VAL_SIZE):
            return make_goten_qm9_split(n_molecules, seed=eff_seed)
        if n_molecules >= 10:
            n_tr = max(2, int(round(n_molecules * (110_000 / 130_831))))
            n_va = max(1, int(round(n_molecules * (10_000 / 130_831))))
            return make_goten_qm9_split(n_molecules, seed=eff_seed, train_size=n_tr, val_size=n_va)
        return np.zeros(n_molecules, dtype=np.int8)

    if mode == "qm9":
        if record_splits and all(s is not None for s in record_splits):
            return np.asarray([int(s) for s in record_splits], dtype=np.int8)  # type: ignore[arg-type]
        if n_molecules > (QM9_TRAIN_SIZE + QM9_VAL_SIZE):
            return make_goten_qm9_split(n_molecules, seed=seed)
        return make_split(n_molecules, seed=seed, n_val=DEFAULT_VAL_SIZE, n_test=DEFAULT_TEST_SIZE)

    if mode == "pcq_official":
        # Official OGB-LSC PCQM4Mv2 training set: 100% of the 3,378,606 DFT-paired molecules
        # are used for training; evaluation runs on the external 73,545 official OGB valid set.
        if record_splits and all(s is not None for s in record_splits):
            return np.asarray([int(s) for s in record_splits], dtype=np.int8)  # type: ignore[arg-type]
        return np.zeros(n_molecules, dtype=np.int8)

    if mode == "pcq":
        if record_splits and all(s is not None for s in record_splits):
            return np.asarray([int(s) for s in record_splits], dtype=np.int8)  # type: ignore[arg-type]
        if n_molecules > PCQ_INTERNAL_VAL_SIZE:
            return make_split(n_molecules, seed=seed, n_val=PCQ_INTERNAL_VAL_SIZE, n_test=0)
        if n_molecules >= 10:
            n_val = max(1, int(round(n_molecules * 0.1)))
            return make_split(n_molecules, seed=seed, n_val=n_val, n_test=0)
        return np.zeros(n_molecules, dtype=np.int8)

    if mode in ("m3d", "m3d_random"):
        # Official Molecule3D protocol (Xu et al., NeurIPS 2021; GotenNet, ICLR 2025): 60% / 20% / 20%
        if record_splits and all(s is not None for s in record_splits):
            return np.asarray([int(s) for s in record_splits], dtype=np.int8)  # type: ignore[arg-type]
        if split_file:
            idx_arr = (
                np.arange(n_molecules, dtype=np.int64)
                if mol_indices is None
                else np.asarray(mol_indices, dtype=np.int64)
            )
            return load_external_split(split_file, idx_arr)
        if n_molecules >= 10:
            n_val = max(1, int(round(n_molecules * M3D_OFFICIAL_VAL_FRAC)))
            n_test = max(1, int(round(n_molecules * M3D_OFFICIAL_TEST_FRAC)))
            return make_split(n_molecules, seed=seed, n_val=n_val, n_test=n_test)
        return np.zeros(n_molecules, dtype=np.int8)

    raise ValueError(
        f"Unsupported split_mode {split_mode!r}; choose from "
        "('auto', 'qm9', 'qm9_goten', 'pcq', 'pcq_official', 'm3d_random', 'm3d_scaffold', 'scaffold', 'record', 'file')"
    )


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
    pos_dft_list: list[np.ndarray] = []
    has_all_pos_dft = bool(rows) and all(row.get("pos_dft") is not None for row in rows)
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
        if has_all_pos_dft:
            pos_dft_list.append(np.asarray(row["pos_dft"], dtype=np.float32))
        acc["bond_pairs"].append(feats.bond_pairs.astype(np.int16))
        acc["bond_fields"].append(feats.bond_fields.astype(np.int8))
        acc["bond_class"].append(feats.bond_class.astype(np.int8))
        acc["spd"].append(feats.spd.astype(np.int8).ravel())
        acc["spd_line"].append(feats.spd_line.astype(np.int8).ravel())
        acc["line_shared"].append(feats.line_shared.astype(np.int16).ravel())
        targets_list.append(np.asarray(row["targets"], dtype=np.float64))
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
            else np.zeros((0, N_TARGETS), dtype=np.float64)
        ),
        "index": np.asarray(index_list, dtype=np.int64),
    }

    for name, arr in arrays.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), arr)
    if has_all_pos_dft and pos_dft_list:
        np.save(os.path.join(out_dir, "pos_dft.npy"), np.concatenate(pos_dft_list))

    stats = {
        "n_molecules": len(index_list),
        "n_atoms": int(arrays["atom_offsets"][-1]),
        "n_bonds": int(arrays["bond_offsets"][-1]),
        "max_atoms": int(np.diff(arrays["atom_offsets"]).max()) if index_list else 0,
        "max_bonds": int(np.diff(arrays["bond_offsets"]).max()) if index_list else 0,
        "has_pos_dft": has_all_pos_dft,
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


def load_cache_arrays(cache_dir: str, *, split_name: str = "split") -> dict[str, np.ndarray]:
    """Memory-map all required cache arrays (and optional ``split`` / ``pos_dft``) from ``cache_dir``."""
    missing = [
        name for name in CACHE_ARRAYS if not os.path.exists(os.path.join(cache_dir, f"{name}.npy"))
    ]
    if missing:
        raise FileNotFoundError(f"Incomplete cache directory {cache_dir!r}, missing: {missing}")
    arrays = {
        name: np.load(os.path.join(cache_dir, f"{name}.npy"), mmap_mode="r")
        for name in CACHE_ARRAYS
    }
    stem = split_name[:-4] if split_name.endswith(".npy") else split_name
    split_path = os.path.join(cache_dir, f"{stem}.npy")
    if os.path.exists(split_path):
        arrays["split"] = np.load(split_path, mmap_mode="r")
    elif stem != "split":
        raise FileNotFoundError(
            f"Requested split file {split_path!r} does not exist in cache directory {cache_dir!r}."
        )
    pos_dft_path = os.path.join(cache_dir, "pos_dft.npy")
    if os.path.exists(pos_dft_path):
        arrays["pos_dft"] = np.load(pos_dft_path, mmap_mode="r")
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
    out = {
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
        "targets": np.asarray(arrays["targets"][row], dtype=np.float64),
    }
    if "pos_dft" in arrays:
        out["pos_dft"] = np.asarray(arrays["pos_dft"][a0:a1], dtype=np.float32)
    return out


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
