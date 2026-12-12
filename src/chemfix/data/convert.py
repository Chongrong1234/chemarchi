"""Streaming multiprocessing converter: ``pairs`` JSONL(.gz) -> cache + plans.

Eliminates all convention gaps between upstream ``pairs`` records and trainers:
1. Dihedral sign flip: ``tau_trainer = -tau_pairs``, self-verified per plane
   within 0.05 deg against ``compute_dihedral_deg``.
2. 1-based basin class indices (slot 0 is reserved for 'stay') recomputed
   directly from ``chemfix.constants`` calibrated centers (no AST eval hacks).
3. ``quad_delta`` stored in radians; ``gap`` normalized to meV at column 4.
4. Planes sorted by topological execution ``order``; subtrees oriented so the
   rotated ``side`` contains anchor ``d`` (``+dtau => +tau``); degenerate
   collinear axes (> 175 deg) discarded.
"""

from __future__ import annotations

import gzip
import json
import os
import time
from collections.abc import Iterator
from multiprocessing import Pool
from typing import Any

import numpy as np

from ..chem.dihedral import (
    assign_basin_label,
    compute_dihedral_deg,
    is_axis_degenerate,
    wrap_deg,
)
from ..chem.features import featurize_from_record, rdkit_available, rebuild_rdkit_mol
from ..chem.graph import component_without_edge, find_simple_rings
from ..constants import (
    EV_TO_MEV,
    GAP_TARGET_INDEX,
    HA_TO_MEV,
    N_TARGETS,
    PLANE_RING,
    TAU_SELF_CHECK_TOL_DEG,
)
from .cache_io import make_split, write_cache, write_plans


def build_plan_from_record(
    rec: dict[str, Any],
    pos: np.ndarray,
    *,
    mol: Any | None = None,
    allow_no_rdkit: bool = False,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Build a verified torsion/plane surgery plan for one ``pairs`` record."""
    planes = rec.get("planes") or []
    z = rec["z"]
    n = len(z)
    counters = {
        "n_planes": len(planes),
        "tau_mismatch": 0,
        "side_ambiguous": 0,
        "ring_missing": 0,
        "degenerate_axis": 0,
        "order_cycle": int(bool(rec.get("order_cycle"))),
    }
    if not planes:
        return _empty_plan(n), counters

    heavy_neighbors: list[list[int]] = [[] for _ in range(n)]
    adj: list[list[int]] = [[] for _ in range(n)]
    for bond in rec["bonds"]:
        a, b = int(bond[0]), int(bond[1])
        adj[a].append(b)
        adj[b].append(a)
        if int(z[a]) > 1 and int(z[b]) > 1:
            heavy_neighbors[a].append(b)
            heavy_neighbors[b].append(a)

    rings: list[tuple[int, ...]] | None = None
    valid_rows: list[tuple[tuple[int, int, int, int], np.ndarray, int, int, float, int, int]] = []

    for plane in sorted(planes, key=lambda item: int(item.get("order", 0))):
        ptype = int(plane["type"])
        u, v = int(plane["u"]), int(plane["v"])
        side = [int(s) for s in plane["side"]]
        ring_size = int(plane.get("ring_size", 0))

        if ptype == PLANE_RING:
            if rings is None:
                if mol is not None:
                    rings = [tuple(int(x) for x in r) for r in mol.GetRingInfo().AtomRings()]
                elif allow_no_rdkit:
                    rings = find_simple_rings(adj, max_ring_size=max(8, ring_size))
                else:
                    raise ImportError("RDKit is required to reconstruct ring planes (type 4).")
            cands = [r for r in rings if len(r) == ring_size and u in r and v in r]
            if not cands:
                counters["ring_missing"] += 1
                continue
            r0 = cands[0]
            k0 = r0.index(u)
            rr = r0[k0:] + r0[:k0]
            k = rr.index(v)
            if not (2 <= k <= len(rr) - 2):
                counters["ring_missing"] += 1
                continue
            prev_a, next_d = rr[k - 1], rr[(k + 1) % len(rr)]
            quad = (prev_a, u, v, next_d)
            side_set = set(side)
            if next_d in side_set and prev_a not in side_set:
                pass
            elif prev_a in side_set and next_d not in side_set:
                quad = (next_d, v, u, prev_a)
            else:
                counters["side_ambiguous"] += 1
                continue
        else:
            nu = [a for a in heavy_neighbors[u] if a != v]
            nv = [a for a in heavy_neighbors[v] if a != u]
            if not nu or not nv:
                counters["side_ambiguous"] += 1
                continue
            a_min, d_min = min(nu), min(nv)
            comp_v = component_without_edge(adj, v, (u, v))
            if side and side[0] in comp_v:
                quad = (a_min, u, v, d_min)
            elif side:
                quad = (d_min, v, u, a_min)
            else:
                quad = (a_min, u, v, d_min)

        if is_axis_degenerate(quad, pos):
            counters["degenerate_axis"] += 1
            continue

        tau_hat = compute_dihedral_deg(quad, pos)
        if abs(float(wrap_deg(tau_hat + float(plane["tau_r"])))) > TAU_SELF_CHECK_TOL_DEG:
            counters["tau_mismatch"] += 1
            continue

        tau_dft_trainer = -float(plane["tau_d"])
        basin_1based, delta_rad = assign_basin_label(tau_dft_trainer, ptype, ring_size)
        sub_mask = np.zeros(n, dtype=bool)
        sub_mask[side] = True
        valid_rows.append(
            (quad, sub_mask, ptype, basin_1based, delta_rad, ring_size, int(plane["depth"]))
        )

    if not valid_rows:
        return _empty_plan(n), counters

    plan_dict = {
        "quad_atoms": np.asarray([r[0] for r in valid_rows], dtype=np.int32),
        "quad_sub": np.stack([r[1] for r in valid_rows]),
        "quad_type": np.asarray([r[2] for r in valid_rows], dtype=np.int8),
        "quad_basin": np.asarray([r[3] for r in valid_rows], dtype=np.int8),
        "quad_delta": np.asarray([r[4] for r in valid_rows], dtype=np.float32),
        "quad_ring": np.asarray([r[5] for r in valid_rows], dtype=np.int8),
        "quad_depth": np.asarray([r[6] for r in valid_rows], dtype=np.int16),
    }
    return plan_dict, counters


def _empty_plan(n_atoms: int) -> dict[str, Any]:
    return {
        "quad_atoms": np.zeros((0, 4), dtype=np.int32),
        "quad_sub": np.zeros((0, n_atoms), dtype=bool),
        "quad_type": np.zeros(0, dtype=np.int8),
        "quad_basin": np.zeros(0, dtype=np.int8),
        "quad_delta": np.zeros(0, dtype=np.float32),
        "quad_ring": np.zeros(0, dtype=np.int8),
        "quad_depth": np.zeros(0, dtype=np.int16),
    }


def _convert_line_worker(args: tuple[str, float, bool]) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Worker entrypoint: parse raw JSONL line, featurize, and build plan."""
    line, gap_scale, allow_no_rdkit = args
    try:
        rec = json.loads(line)
        z, pos, bonds = rec["z"], rec["pos"], rec["bonds"]
        if not bonds:
            return None, {"mol_fail": 1}

        mol = rebuild_rdkit_mol(z, bonds) if rdkit_available() else None
        if mol is None and not allow_no_rdkit:
            return None, {"mol_fail": 1}

        feats = featurize_from_record(z, pos, bonds, mol=mol, allow_no_rdkit=allow_no_rdkit)
        if feats is None or feats.bond_pairs.shape[0] == 0:
            return None, {"mol_fail": 1}

        plan, counters = build_plan_from_record(
            rec, feats.pos, mol=mol, allow_no_rdkit=allow_no_rdkit
        )
        targets = np.full(N_TARGETS, np.nan, dtype=np.float32)
        gap = rec.get("gap")
        if gap is not None:
            targets[GAP_TARGET_INDEX] = float(gap) * gap_scale

        counters.setdefault("mol_fail", 0)
        mol_idx = int(rec.get("key", rec.get("index", 0)))
        return {
            "feats": feats,
            "plan": plan,
            "targets": targets,
            "index": mol_idx,
        }, counters
    except ImportError:
        raise
    except Exception:
        return None, {"mol_fail": 1, "mol_exception": 1}


def _iter_jsonl_lines(path: str, limit: int | None = None) -> Iterator[str]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if limit is not None and idx >= limit:
                break
            stripped = line.strip()
            if stripped:
                yield stripped


def convert_pairs_to_cache(
    pairs_path: str,
    cache_out: str,
    plans_out: str,
    gap_unit: str,
    *,
    workers: int = 1,
    limit: int | None = None,
    stats_out: str | None = None,
    seed: int = 42,
    allow_no_rdkit: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream-convert a ``pairs`` JSONL(.gz) archive into ``cache_out`` and ``plans_out``."""
    if gap_unit not in ("ha", "ev"):
        raise ValueError(f"gap_unit must be 'ha' or 'ev', got {gap_unit!r}")
    if not allow_no_rdkit and not rdkit_available():
        raise ImportError(
            "RDKit is required for production pairs conversion. "
            "Install rdkit or pass --allow-no-rdkit for non-RDKit testing."
        )

    gap_scale = HA_TO_MEV if gap_unit == "ha" else EV_TO_MEV
    counters: dict[str, int] = {
        "mol_fail": 0,
        "n_planes": 0,
        "tau_mismatch": 0,
        "side_ambiguous": 0,
        "ring_missing": 0,
        "degenerate_axis": 0,
        "order_cycle": 0,
    }
    rows: list[dict[str, Any]] = []
    jobs = ((line, gap_scale, allow_no_rdkit) for line in _iter_jsonl_lines(pairs_path, limit))
    t0 = time.time()
    n_in = 0

    if workers > 1:
        with Pool(workers) as pool:
            for i, (row, cnt) in enumerate(pool.imap(_convert_line_worker, jobs, chunksize=64)):
                for k, v in cnt.items():
                    counters[k] = counters.get(k, 0) + v
                if row is not None:
                    rows.append(row)
                n_in = i + 1
                if verbose and (i + 1) % 20_000 == 0:
                    rate = (i + 1) / max(1e-6, time.time() - t0)
                    print(f"[convert] {i + 1} records ({rate:.0f}/s)", flush=True)
    else:
        for i, (row, cnt) in enumerate(map(_convert_line_worker, jobs)):
            for k, v in cnt.items():
                counters[k] = counters.get(k, 0) + v
            if row is not None:
                rows.append(row)
            n_in = i + 1
            if verbose and (i + 1) % 5_000 == 0:
                rate = (i + 1) / max(1e-6, time.time() - t0)
                print(f"[convert] {i + 1} records ({rate:.0f}/s)", flush=True)

    write_cache(rows, cache_out)
    write_plans(rows, plans_out)
    split = make_split(len(rows), seed=seed)
    np.save(os.path.join(cache_out, "split.npy"), split)

    elapsed = round(time.time() - t0, 2)
    stats = {
        "input": os.path.abspath(pairs_path),
        "n_in": n_in,
        "n_out": len(rows),
        "gap_unit": gap_unit,
        "counters": counters,
        "tau_tol_deg": TAU_SELF_CHECK_TOL_DEG,
        "elapsed_s": elapsed,
    }
    clean_cache_out = cache_out.rstrip("/\\")
    stats_path = stats_out or f"{clean_cache_out}_convert_stats.json"
    os.makedirs(os.path.dirname(os.path.abspath(stats_path)) or ".", exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)

    if verbose:
        print(
            f"[convert] done {len(rows)}/{n_in} ({elapsed:.1f}s) -> "
            f"cache={cache_out} plans={plans_out}",
            flush=True,
        )
    return stats
