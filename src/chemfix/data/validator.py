"""Offline integrity and SO(3) depth-order validator for converted caches & plans."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

from ..chem.dihedral import basin_centers_rad, validate_depth_order
from ..constants import (
    CACHE_ARRAYS,
    GAP_TARGET_INDEX,
    N_TARGETS,
    PLAN_ARRAYS,
)
from .cache_io import close_mmap_dict


@dataclass
class ValidationReport:
    """Structured result of ``validate_pairs_cache``."""

    ok: bool
    n_molecules: int = 0
    n_planes: int = 0
    depth_violations: int = 0
    label_errors: int = 0
    gap_mean_mev: float = float("nan")
    gap_min_mev: float = float("nan")
    gap_max_mev: float = float("nan")
    failures: list[str] = field(default_factory=list)


def validate_pairs_cache(
    cache_dir: str,
    plan_dir: str,
    *,
    sample_size: int = 200,
    allow_unlabeled: bool = False,
    verbose: bool = True,
) -> ValidationReport:
    """Verify binary layout, label domains, physical units, and SO(3) execution order."""
    failures: list[str] = []

    def _require(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)
            if verbose:
                print(f"[FAIL] {msg}", flush=True)

    ca: dict[str, np.ndarray] = {}
    pa: dict[str, np.ndarray] = {}
    try:
        for name in CACHE_ARRAYS:
            p = os.path.join(cache_dir, f"{name}.npy")
            _require(os.path.exists(p), f"cache missing {name}.npy")
            if os.path.exists(p):
                ca[name] = np.load(p, mmap_mode="r")

        for name in PLAN_ARRAYS:
            p = os.path.join(plan_dir, f"{name}.npy")
            _require(os.path.exists(p), f"plans missing {name}.npy")
            if os.path.exists(p):
                pa[name] = np.load(p, mmap_mode="r")

        if failures:
            return ValidationReport(ok=False, failures=failures)

        n_mol = int(len(ca["index"]))
        _require(int(ca["atom_offsets"][-1]) == len(ca["z"]), "atom_offsets[-1] != len(z)")
        _require(
            int(ca["bond_offsets"][-1]) == len(ca["bond_pairs"]),
            "bond_offsets[-1] != len(bond_pairs)",
        )
        _require(ca["targets"].shape == (n_mol, N_TARGETS), "targets shape mismatch")

        gap_mean = gap_min = gap_max = float("nan")
        if n_mol > 0:
            gap = np.asarray(ca["targets"][:, GAP_TARGET_INDEX], dtype=np.float64)
            finite_gap = np.isfinite(gap)
            if not allow_unlabeled:
                _require(bool(finite_gap.all()), "targets[:, 4] (gap) contains NaN/Inf")
            if bool(finite_gap.any()):
                gap_mean = float(np.nanmean(gap))
                gap_min = float(np.nanmin(gap))
                gap_max = float(np.nanmax(gap))
                _require(
                    500.0 < gap_mean < 30_000.0,
                    f"gap mean {gap_mean:.1f} meV outside physical bounds (500..30000 meV)",
                )

        split_path = os.path.join(cache_dir, "split.npy")
        _require(os.path.exists(split_path), "cache missing split.npy")
        if os.path.exists(split_path):
            split_arr = np.load(split_path, mmap_mode="r")
            _require(len(split_arr) == n_mol, "split.npy length != n_molecules")

        scaf_split_path = os.path.join(cache_dir, "split_scaffold.npy")
        if os.path.exists(scaf_split_path):
            scaf_arr = np.load(scaf_split_path, mmap_mode="r")
            _require(len(scaf_arr) == n_mol, "split_scaffold.npy length != n_molecules")

        pos_dft_path = os.path.join(cache_dir, "pos_dft.npy")
        if os.path.exists(pos_dft_path):
            pos_dft_arr = np.load(pos_dft_path, mmap_mode="r")
            _require(
                pos_dft_arr.shape == ca["pos"].shape,
                f"pos_dft.npy shape {pos_dft_arr.shape} != pos.npy shape {ca['pos'].shape}",
            )

        _require(len(pa["n_atoms"]) == n_mol, "plan row count != cache row count")
        n_planes = int(pa["quad_offsets"][-1])
        _require(
            n_planes * 4 == int(np.asarray(pa["quad_atoms"]).size),
            "quad_atoms size != 4 * quad_offsets[-1]",
        )
        _require(
            int(pa["quad_suboffsets"][-1]) == len(pa["quad_sub"]),
            "quad_suboffsets[-1] != len(quad_sub)",
        )
        for col in ("quad_type", "quad_basin", "quad_delta", "quad_ring", "quad_depth"):
            _require(len(pa[col]) == n_planes, f"{col} length != total planes ({n_planes})")

        if failures:
            return ValidationReport(
                ok=False,
                n_molecules=n_mol,
                n_planes=n_planes,
                gap_mean_mev=gap_mean,
                gap_min_mev=gap_min,
                gap_max_mev=gap_max,
                failures=failures,
            )

        rng = np.random.default_rng(0)
        probe_rows = (
            set(rng.choice(n_mol, size=min(sample_size, n_mol), replace=False).tolist())
            if n_mol > 0
            else set()
        )

        depth_violations = 0
        label_errors = 0
        for row in range(n_mol):
            n = int(pa["n_atoms"][row])
            a0, a1 = int(ca["atom_offsets"][row]), int(ca["atom_offsets"][row + 1])
            _require(n == (a1 - a0), f"row {row}: plan n_atoms != cache atom count")
            o0, o1 = int(pa["quad_offsets"][row]), int(pa["quad_offsets"][row + 1])
            if o1 == o0:
                continue
            q = o1 - o0
            quads = np.asarray(pa["quad_atoms"][o0:o1], dtype=np.int64).reshape(q, 4)
            s0, s1 = int(pa["quad_suboffsets"][row]), int(pa["quad_suboffsets"][row + 1])
            sub = np.asarray(pa["quad_sub"][s0:s1], dtype=bool).reshape(q, n)
            _require(
                bool((quads >= 0).all() and (quads < n).all()),
                f"row {row}: quad atom index out of bounds [0, {n})",
            )

            types = np.asarray(pa["quad_type"][o0:o1], dtype=np.int64)
            basins = np.asarray(pa["quad_basin"][o0:o1], dtype=np.int64)
            deltas = np.asarray(pa["quad_delta"][o0:o1], dtype=np.float64)
            rings = np.asarray(pa["quad_ring"][o0:o1], dtype=np.int64)
            depths = np.asarray(pa["quad_depth"][o0:o1], dtype=np.int64)

            min_basin = 0 if allow_unlabeled else 1
            if not (
                bool(((basins >= min_basin) & (basins <= 3)).all())
                and bool((np.abs(deltas) <= math.pi + 1e-4).all())
                and bool(((types >= 1) & (types <= 4)).all())
            ):
                _require(False, f"row {row}: plane labels out of valid domain")

            depth_violations += validate_depth_order(quads, sub, depths)

            if row in probe_rows:
                for j in range(q):
                    if allow_unlabeled and int(basins[j]) == 0:
                        continue
                    try:
                        cs = basin_centers_rad(int(types[j]), int(rings[j]))
                        if not (1 <= int(basins[j]) <= len(cs)):
                            label_errors += 1
                    except KeyError:
                        label_errors += 1

        _require(depth_violations == 0, f"SO(3) depth-order violations: {depth_violations}")
        _require(label_errors == 0, f"basin slot/center inconsistencies: {label_errors}")

        ok = len(failures) == 0
        if verbose:
            print(
                f"[validate] molecules={n_mol} planes={n_planes} "
                f"gap_mean={gap_mean:.1f}meV depth_viol={depth_violations} "
                f"RESULT: {'OK' if ok else 'FAIL'}",
                flush=True,
            )
        return ValidationReport(
            ok=ok,
            n_molecules=n_mol,
            n_planes=n_planes,
            depth_violations=depth_violations,
            label_errors=label_errors,
            gap_mean_mev=gap_mean,
            gap_min_mev=gap_min,
            gap_max_mev=gap_max,
            failures=failures,
        )
    finally:
        close_mmap_dict(ca)
        close_mmap_dict(pa)
