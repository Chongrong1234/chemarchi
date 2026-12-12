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
import re
import time
from collections.abc import Iterator
from multiprocessing import Pool
from typing import Any

import numpy as np

from ..chem.dihedral import (
    assign_basin_label,
    compute_dihedral_deg,
    is_axis_degenerate,
    reconstruct_oracle_dft_pos_numpy,
    wrap_deg,
)
from ..chem.features import (
    compute_scaffold_key,
    featurize_from_record,
    rdkit_available,
    rebuild_rdkit_mol,
)
from ..chem.graph import component_without_edge, find_simple_rings
from ..constants import (
    EV_TO_MEV,
    GAP_TARGET_INDEX,
    HA_TO_MEV,
    N_TARGETS,
    PCQ_INTERNAL_VAL_SIZE,
    PLANE_RING,
    QM9_ENERGETIC_TARGETS,
    TARGET_KEY_ALIASES,
    TARGET_NAMES,
    TAU_SELF_CHECK_TOL_DEG,
)
from .cache_io import make_scaffold_split, make_split, resolve_dataset_split, write_cache, write_plans
from .leakage import disambiguate_multishard_indices
from .smiles_eval import embed_demol_single_rdkit_conformer_on_mol

VALID_RDKIT_CONFORMER_MODES: tuple[str, ...] = ("recorded", "demol_single", "etkdg_single")


def _regenerate_single_rdkit_pos_and_realign_plan(
    mol: Any,
    old_pos: np.ndarray,
    plan: dict[str, Any],
    pos_dft: np.ndarray,
    *,
    seed: int,
    mmff_relax: bool,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray, str]:
    """Replace pre-screened MMFF best-of-16 ``old_pos`` with a DeMol single-conformer RDKit ``pos``.

    Preserves exact atom ordering ``0..N-1``, transfers 3D R/S & E/Z stereochemistry from
    ``pos_dft`` before embedding a single conformer (``num_confs=1``, zero MMFF energy screening),
    and re-disambiguates graph automorphisms (VF2) so ``pos_dft`` and ``(quad_basin, quad_delta)``
    remain symmetry-aligned with the new single-conformer RDKit coordinates.
    """
    from rdkit import Chem

    n = int(old_pos.shape[0])
    conf_ref = Chem.Conformer(n)
    dft_f64 = np.asarray(pos_dft, dtype=np.float64)
    for idx_a in range(n):
        conf_ref.SetAtomPosition(
            idx_a, (float(dft_f64[idx_a, 0]), float(dft_f64[idx_a, 1]), float(dft_f64[idx_a, 2]))
        )
    mol.RemoveAllConformers()
    mol.AddConformer(conf_ref, assignId=True)
    try:
        Chem.AssignStereochemistryFrom3D(mol)
    except Exception:
        pass
    finally:
        # Immediately purge temporary DFT reference coordinates from mol before RDKit embedding
        mol.RemoveAllConformers()

    pos_new, tier = embed_demol_single_rdkit_conformer_on_mol(
        mol, seed=int(seed), mmff_relax=mmff_relax
    )

    quads = np.asarray(plan["quad_atoms"], dtype=np.int32).reshape(-1, 4)
    if quads.shape[0] == 0:
        return pos_new, plan, pos_dft, tier

    qtypes = np.asarray(plan["quad_type"], dtype=np.int8)
    qbasins = np.asarray(plan["quad_basin"], dtype=np.int8).copy()
    qdeltas = np.asarray(plan["quad_delta"], dtype=np.float32).copy()
    qrings = np.asarray(plan["quad_ring"], dtype=np.int8)

    # VF2 graph automorphism disambiguation: align symmetric groups (e.g. phenyl/CH3/COO-) to pos_new
    aligned_dft = np.asarray(pos_dft, dtype=np.float32)
    labeled_idx = [j for j in range(quads.shape[0]) if int(qbasins[j]) > 0]
    if labeled_idx:
        try:
            matches = list(mol.GetSubstructMatches(mol, uniquify=False, maxMatches=64))
        except Exception:
            matches = []
        if len(matches) > 1:
            tau_new = [compute_dihedral_deg(quads[j], pos_new) for j in labeled_idx]
            best_score = float("inf")
            best_cand = aligned_dft
            for perm in matches:
                if len(perm) != n:
                    continue
                cand = aligned_dft[np.asarray(perm, dtype=np.int64)]
                score = 0.0
                for loc_k, j in enumerate(labeled_idx):
                    diff = float(wrap_deg(compute_dihedral_deg(quads[j], cand) - tau_new[loc_k]))
                    score += diff * diff
                if score < best_score:
                    best_score = score
                    best_cand = cand
            aligned_dft = np.asarray(best_cand, dtype=np.float32)

        for j in labeled_idx:
            tau_dft_j = compute_dihedral_deg(quads[j], aligned_dft)
            b_j, d_j = assign_basin_label(tau_dft_j, int(qtypes[j]), int(qrings[j]))
            qbasins[j] = np.int8(b_j)
            qdeltas[j] = np.float32(d_j)

    keep = [
        j for j in range(quads.shape[0]) if not is_axis_degenerate(quads[j], pos_new)
    ]
    if not keep:
        return pos_new, _empty_plan(n), aligned_dft, tier

    keep_arr = np.asarray(keep, dtype=np.int64)
    updated_plan = {
        "quad_atoms": quads[keep_arr],
        "quad_sub": np.asarray(plan["quad_sub"], dtype=bool)[keep_arr],
        "quad_type": qtypes[keep_arr],
        "quad_basin": qbasins[keep_arr],
        "quad_delta": qdeltas[keep_arr],
        "quad_ring": qrings[keep_arr],
        "quad_depth": np.asarray(plan["quad_depth"], dtype=np.int16)[keep_arr],
    }
    return pos_new, updated_plan, aligned_dft, tier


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
        if plane.get("tau_r") is not None:
            if abs(float(wrap_deg(tau_hat + float(plane["tau_r"])))) > TAU_SELF_CHECK_TOL_DEG:
                counters["tau_mismatch"] += 1
                continue

        if plane.get("tau_d") is not None:
            tau_dft_trainer = -float(plane["tau_d"])
            basin_1based, delta_rad = assign_basin_label(tau_dft_trainer, ptype, ring_size)
        else:
            # Unlabeled inference record (e.g. official PCQM4Mv2 valid/test-dev SMILES):
            # surgery executes on the plane while geometry supervision is masked out (basin==0).
            basin_1based, delta_rad = 0, 0.0
        sub_mask = np.zeros(n, dtype=bool)
        sub_mask[side] = True
        valid_rows.append(
            (quad, sub_mask, ptype, basin_1based, delta_rad, ring_size, int(plane.get("depth", 1)))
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


def _parse_record_split(raw_split: Any) -> int | None:
    if raw_split is None:
        return None
    if isinstance(raw_split, (int, np.integer)):
        val = int(raw_split)
        return val if val in (0, 1, 2) else None
    s = str(raw_split).strip().lower()
    if s in ("0", "train"):
        return 0
    if s in ("1", "val", "valid", "validation"):
        return 1
    if s in ("2", "test", "test_dev", "test-dev"):
        return 2
    return None


def _convert_line_worker(
    args: tuple[str, float, bool, bool, bool, str, int],
) -> tuple[dict[str, Any] | None, dict[str, int]]:
    """Worker entrypoint: parse raw JSONL line, featurize, and build plan."""
    line, gap_scale, allow_no_rdkit, need_scaffold, save_oracle_pos, rdkit_conformer_mode, base_seed = args
    try:
        rec = json.loads(line)
        z, pos, bonds = rec["z"], rec["pos"], rec["bonds"]
        if not bonds:
            return None, {"mol_fail": 1}

        mol = rebuild_rdkit_mol(z, bonds) if rdkit_available() else None
        if mol is None and not allow_no_rdkit:
            return None, {"mol_fail": 1}

        mol_idx = int(rec.get("key", rec.get("index", 0)))
        old_pos_arr = np.asarray(pos, dtype=np.float32)
        plan, counters = build_plan_from_record(
            rec, old_pos_arr, mol=mol, allow_no_rdkit=allow_no_rdkit
        )

        raw_dft = rec.get("pos_dft", rec.get("dft_pos", rec.get("pos_d")))
        pos_dft: np.ndarray | None = None
        need_dft = bool(save_oracle_pos or rdkit_conformer_mode != "recorded")
        if raw_dft is not None and len(raw_dft) == len(z):
            pos_dft = np.asarray(raw_dft, dtype=np.float32)
        elif need_dft:
            pos_dft = reconstruct_oracle_dft_pos_numpy(old_pos_arr, plan)

        active_pos: Any = old_pos_arr
        if rdkit_conformer_mode != "recorded":
            if mol is not None:
                assert pos_dft is not None
                active_pos, plan, pos_dft, _tier = _regenerate_single_rdkit_pos_and_realign_plan(
                    mol,
                    old_pos_arr,
                    plan,
                    pos_dft,
                    seed=int(base_seed),
                    mmff_relax=(rdkit_conformer_mode == "demol_single"),
                )
                counters["regen_single_rdkit"] = 1
            elif not allow_no_rdkit:
                raise ImportError(
                    f"RDKit is required for rdkit_conformer_mode={rdkit_conformer_mode!r}."
                )

        if not save_oracle_pos:
            pos_dft = None

        feats = featurize_from_record(z, active_pos, bonds, mol=mol, allow_no_rdkit=allow_no_rdkit)
        if feats is None or feats.bond_pairs.shape[0] == 0:
            return None, {"mol_fail": 1}

        targets = np.full(N_TARGETS, np.nan, dtype=np.float64)
        raw_targets = rec.get("targets")
        if isinstance(raw_targets, (list, tuple)) and len(raw_targets) > 0:
            for col_i in range(min(N_TARGETS, len(raw_targets))):
                val_i = raw_targets[col_i]
                if val_i is not None:
                    t_name = TARGET_NAMES[col_i]
                    scale_i = gap_scale if t_name in QM9_ENERGETIC_TARGETS else 1.0
                    targets[col_i] = float(val_i) * scale_i
        for col_i, t_name in enumerate(TARGET_NAMES):
            for alias in TARGET_KEY_ALIASES.get(t_name, (t_name,)):
                if alias in rec and rec[alias] is not None:
                    scale_i = gap_scale if t_name in QM9_ENERGETIC_TARGETS else 1.0
                    targets[col_i] = float(rec[alias]) * scale_i
                    break

        scaffold_key = (
            compute_scaffold_key(z, bonds, mol=mol) if need_scaffold else ""
        )

        counters.setdefault("mol_fail", 0)
        return {
            "feats": feats,
            "plan": plan,
            "targets": targets,
            "index": mol_idx,
            "split": _parse_record_split(rec.get("split")),
            "scaffold": scaffold_key,
            "pos_dft": pos_dft,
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
    split_mode: str = "qm9",
    split_file: str | None = None,
    also_scaffold_split: bool = False,
    also_internal_val: bool = False,
    save_oracle_pos: bool = False,
    rdkit_conformer_mode: str = "recorded",
    val_size: int | None = None,
    test_size: int | None = None,
    allow_no_rdkit: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream-convert a ``pairs`` JSONL(.gz) archive into ``cache_out`` and ``plans_out``."""
    if gap_unit not in ("ha", "ev"):
        raise ValueError(f"gap_unit must be 'ha' or 'ev', got {gap_unit!r}")
    if rdkit_conformer_mode not in VALID_RDKIT_CONFORMER_MODES:
        raise ValueError(
            f"rdkit_conformer_mode must be one of {VALID_RDKIT_CONFORMER_MODES}, got {rdkit_conformer_mode!r}"
        )
    if not allow_no_rdkit and not rdkit_available():
        raise ImportError(
            "RDKit is required for production pairs conversion. "
            "Install rdkit or pass --allow-no-rdkit for non-RDKit testing."
        )

    need_scaffold = bool(
        also_scaffold_split or split_mode.strip().lower() in ("scaffold", "m3d_scaffold")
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
    jobs = (
        (
            line,
            gap_scale,
            allow_no_rdkit,
            need_scaffold,
            save_oracle_pos,
            rdkit_conformer_mode,
            int(seed),
        )
        for line in _iter_jsonl_lines(pairs_path, limit)
    )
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

    raw_mol_indices = np.asarray([int(r["index"]) for r in rows], dtype=np.int64)
    mol_indices, n_shards_detected = disambiguate_multishard_indices(raw_mol_indices)
    if n_shards_detected > 1:
        for row_item, uid in zip(rows, mol_indices.tolist()):
            row_item["index"] = int(uid)

    sidecar_info = _apply_sidecar_targets_to_rows(
        rows,
        raw_mol_indices=raw_mol_indices,
        disambiguated_indices=mol_indices,
        n_shards_detected=n_shards_detected,
        pairs_path=pairs_path,
    )

    write_cache(rows, cache_out)
    write_plans(rows, plans_out)

    record_splits = [r.get("split") for r in rows]
    scaffold_keys = [str(r.get("scaffold", "")) for r in rows] if need_scaffold else None
    split = resolve_dataset_split(
        len(rows),
        split_mode=split_mode,
        seed=seed,
        mol_indices=mol_indices,
        record_splits=record_splits,
        scaffold_keys=scaffold_keys,
        split_file=split_file,
        n_val_override=val_size,
        n_test_override=test_size,
    )
    np.save(os.path.join(cache_out, "split.npy"), split)

    split_counts = {
        "train": int((split == 0).sum()),
        "val": int((split == 1).sum()),
        "test": int((split == 2).sum()),
    }
    scaffold_split_counts: dict[str, int] | None = None
    if also_scaffold_split and scaffold_keys is not None:
        scaf_split = make_scaffold_split(scaffold_keys, seed=seed)
        np.save(os.path.join(cache_out, "split_scaffold.npy"), scaf_split)
        scaffold_split_counts = {
            "train": int((scaf_split == 0).sum()),
            "val": int((scaf_split == 1).sum()),
            "test": int((scaf_split == 2).sum()),
            "n_unique_scaffolds": len(set(scaffold_keys)),
        }

    if also_internal_val:
        n_rows = len(rows)
        n_iv = PCQ_INTERNAL_VAL_SIZE if n_rows > PCQ_INTERNAL_VAL_SIZE else max(1, n_rows // 10)
        iv_split = make_split(n_rows, seed=seed, n_val=n_iv, n_test=0)
        np.save(os.path.join(cache_out, "split_internal_val.npy"), iv_split)

    raw_dec_mask = os.path.join(os.path.dirname(os.path.abspath(pairs_path)), "pcq_decontaminated_mask.npy")
    if os.path.isfile(raw_dec_mask):
        dec_arr = np.asarray(np.load(raw_dec_mask), dtype=bool)
        if len(dec_arr) == len(rows):
            np.save(os.path.join(cache_out, "decontaminated_mask.npy"), dec_arr)

    elapsed = round(time.time() - t0, 2)
    stats = {
        "input": os.path.abspath(pairs_path),
        "n_in": n_in,
        "n_out": len(rows),
        "gap_unit": gap_unit,
        "split_mode": split_mode,
        "rdkit_conformer_mode": rdkit_conformer_mode,
        "split_counts": split_counts,
        "scaffold_split_counts": scaffold_split_counts,
        "counters": counters,
        "sidecar_targets": sidecar_info,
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


def _enrich_target_matrix_from_sidecar(
    targets_mat: np.ndarray,
    *,
    raw_or_disambiguated_indices: np.ndarray,
    pairs_dir: str,
    single_shard_hint: int | None = None,
) -> dict[str, Any]:
    """Populate all 12 QM9 tasks or all 4 Molecule3D tasks from sidecar `.npz` tables."""
    qm9_sidecar = os.path.join(pairs_dir, "qm9_all_targets.npz")
    m3d_sidecar = os.path.join(pairs_dir, "m3d_all_targets.npz")

    if os.path.isfile(qm9_sidecar):
        npz = np.load(qm9_sidecar, allow_pickle=False)
        dense = np.asarray(npz["targets_mev_and_native"], dtype=np.float64)
        valid_mask = np.asarray(npz["valid_gdb9_mask"], dtype=bool)
        keys = np.asarray(raw_or_disambiguated_indices, dtype=np.int64)
        in_range = (keys >= 0) & (keys < len(valid_mask))
        safe_keys = np.where(in_range, keys, 0)
        hit = in_range & valid_mask[safe_keys]
        if np.any(hit):
            targets_mat[hit] = dense[safe_keys[hit]]
        return {
            "source": os.path.abspath(qm9_sidecar),
            "kind": "qm9_12_tasks",
            "n_enriched": int(hit.sum()),
            "tasks": list(TARGET_NAMES),
        }

    if os.path.isfile(m3d_sidecar):
        npz = np.load(m3d_sidecar, allow_pickle=False)
        shard_offsets = np.asarray(npz["shard_offsets"], dtype=np.int64)
        stride = int(npz["shard_stride"])
        uids = np.asarray(raw_or_disambiguated_indices, dtype=np.int64)
        if single_shard_hint is not None and int(uids.max(initial=0)) < stride:
            shard_ids = np.full_like(uids, int(single_shard_hint))
            within_keys = uids
        else:
            shard_ids = uids // stride
            within_keys = uids % stride
        valid_shard = (shard_ids >= 0) & (shard_ids < len(shard_offsets) - 1)
        safe_s = np.where(valid_shard, shard_ids, 0)
        shard_lens = shard_offsets[safe_s + 1] - shard_offsets[safe_s]
        hit = valid_shard & (within_keys >= 0) & (within_keys < shard_lens)
        if np.any(hit):
            g_rows = shard_offsets[safe_s[hit]] + within_keys[hit]
            targets_mat[hit, TARGET_NAMES.index("mu")] = np.asarray(npz["mu"], dtype=np.float64)[g_rows]
            targets_mat[hit, TARGET_NAMES.index("homo")] = np.asarray(npz["homo_mev"], dtype=np.float64)[g_rows]
            targets_mat[hit, TARGET_NAMES.index("lumo")] = np.asarray(npz["lumo_mev"], dtype=np.float64)[g_rows]
            nan_gap = np.isnan(targets_mat[hit, GAP_TARGET_INDEX])
            if np.any(nan_gap):
                hit_idx = np.flatnonzero(hit)[nan_gap]
                targets_mat[hit_idx, GAP_TARGET_INDEX] = np.asarray(npz["gap_mev"], dtype=np.float64)[g_rows[nan_gap]]
        return {
            "source": os.path.abspath(m3d_sidecar),
            "kind": "m3d_4_tasks",
            "n_enriched": int(hit.sum()),
            "tasks": ["mu", "homo", "lumo", "gap"],
        }

    return {"source": None, "kind": "jsonl_only", "n_enriched": 0}


def _apply_sidecar_targets_to_rows(
    rows: list[dict[str, Any]],
    *,
    raw_mol_indices: np.ndarray,
    disambiguated_indices: np.ndarray,
    n_shards_detected: int,
    pairs_path: str,
) -> dict[str, Any]:
    if not rows:
        return {"source": None, "kind": "empty", "n_enriched": 0}
    pairs_dir = os.path.dirname(os.path.abspath(pairs_path))
    m = re.match(r"^train(\d+)\.jsonl", os.path.basename(pairs_path))
    shard_hint = int(m.group(1)) if (m and n_shards_detected == 1) else None
    mat = np.stack([r["targets"] for r in rows], axis=0)
    idx_for_lookup = disambiguated_indices if os.path.isfile(os.path.join(pairs_dir, "m3d_all_targets.npz")) else raw_mol_indices
    info = _enrich_target_matrix_from_sidecar(
        mat,
        raw_or_disambiguated_indices=idx_for_lookup,
        pairs_dir=pairs_dir,
        single_shard_hint=shard_hint,
    )
    if info.get("n_enriched", 0) > 0:
        for i, r in enumerate(rows):
            r["targets"] = mat[i]
    return info


def backfill_cache_targets(cache_dir: str, pairs_dir: str) -> dict[str, Any]:
    """Backfill all 12 QM9 or all 4 Molecule3D tasks into an existing `cache_dir/targets.npy`."""
    targets_path = os.path.join(cache_dir, "targets.npy")
    index_path = os.path.join(cache_dir, "index.npy")
    if not os.path.isfile(targets_path) or not os.path.isfile(index_path):
        raise FileNotFoundError(f"Missing targets.npy or index.npy in {cache_dir!r}")
    targets_mat = np.asarray(np.load(targets_path), dtype=np.float64).copy()
    mol_indices = np.asarray(np.load(index_path), dtype=np.int64)
    info = _enrich_target_matrix_from_sidecar(
        targets_mat,
        raw_or_disambiguated_indices=mol_indices,
        pairs_dir=pairs_dir,
    )
    if info.get("n_enriched", 0) > 0:
        np.save(targets_path, targets_mat.astype(np.float32 if targets_mat.dtype == np.float32 else np.float64))
    return info
