"""Empirical DFT dihedral basin calibration and anchor-distance geometry audits."""

from __future__ import annotations

import gzip
import json
import os
from typing import Any

import numpy as np

from ..chem.dihedral import compute_dihedral_deg, wrap_deg
from ..constants import (
    BASIN_CENTERS_DEG,
    PLANE_CONJ,
    PLANE_RING,
    PLANE_SP2SP3,
    PLANE_SPSP,
    PLANE_TYPE_NAMES,
    RING_PUCKER_CENTERS_DEG,
)
from .cache_io import close_mmap_dict, load_cache_arrays, load_plan_arrays


def calibrate_basins_from_plans(
    plan_dir: str,
    *,
    out_path: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Audit empirical DFT dihedral distributions against ``BASIN_CENTERS_DEG``."""
    pa = load_plan_arrays(plan_dir)
    try:
        qtype = np.asarray(pa["quad_type"], dtype=np.int64)
        qbasin = np.asarray(pa["quad_basin"], dtype=np.int64)
        qdelta_deg = np.degrees(np.asarray(pa["quad_delta"], dtype=np.float64))
        qring = np.asarray(pa["quad_ring"], dtype=np.int64)

        report: dict[str, Any] = {"total_planes": int(len(qtype))}
        for ptype in (PLANE_CONJ, PLANE_SPSP, PLANE_SP2SP3):
            mask = (qtype == ptype) & (qbasin > 0)
            name = PLANE_TYPE_NAMES[ptype]
            centers = list(BASIN_CENTERS_DEG[ptype])
            if not np.any(mask):
                report[name] = {"n": 0, "prior_centers_deg": centers, "classes": {}}
                continue

            b = qbasin[mask]
            d = qdelta_deg[mask]
            tau = np.asarray(wrap_deg(np.asarray(centers)[b - 1] + d))
            hist, edges = np.histogram(tau, bins=360, range=(-180.0, 180.0))
            peak_deg = float((edges[:-1] + 0.5)[hist.argmax()])
            classes: dict[str, Any] = {}
            for ci, center in enumerate(centers, start=1):
                mc = b == ci
                if not np.any(mc):
                    continue
                dd = d[mc]
                classes[str(ci)] = {
                    "center_prior_deg": center,
                    "frac": round(float(mc.mean()), 4),
                    "delta_mean_deg": round(float(dd.mean()), 2),
                    "delta_std_deg": round(float(dd.std()), 2),
                    "suggested_center_deg": round(float(wrap_deg(center + float(dd.mean()))), 2),
                }
            report[name] = {
                "n": int(mask.sum()),
                "prior_centers_deg": centers,
                "hist_peak_deg": peak_deg,
                "classes": classes,
            }
            if verbose:
                print(f"[{name}] n={int(mask.sum())} prior={centers} peak={peak_deg:.0f} deg")

        ring_mask = (qtype == PLANE_RING) & (qbasin > 0)
        ring_rep: dict[str, Any] = {}
        if np.any(ring_mask):
            b = qbasin[ring_mask]
            d = qdelta_deg[ring_mask]
            rs = qring[ring_mask]
            for size, mag_prior in sorted(RING_PUCKER_CENTERS_DEG.items()):
                ms = rs == size
                if not np.any(ms):
                    continue
                sign = np.where(b[ms] == 1, 1.0, -1.0)
                amp = np.abs(np.asarray(wrap_deg(sign * mag_prior + d[ms])))
                ring_rep[str(size)] = {
                    "prior_mag_deg": mag_prior,
                    "n": int(ms.sum()),
                    "empirical_mag_mean_deg": round(float(amp.mean()), 2),
                    "empirical_mag_p50_deg": round(float(np.median(amp)), 2),
                }
                if verbose:
                    print(
                        f"[ring{size}] n={int(ms.sum())} prior={mag_prior} deg "
                        f"empirical_mean={amp.mean():.1f} deg"
                    )
        report["ring"] = ring_rep

        if out_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False)
        return report
    finally:
        close_mmap_dict(pa)


def calibrate_basins_from_jsonl(
    pairs_path: str,
    *,
    limit: int | None = None,
    out_path: str | None = None,
) -> dict[str, Any]:
    """Audit empirical DFT dihedral distributions directly from raw ``pairs`` JSONL."""
    buckets: dict[int, list[float]] = {1: [], 2: [], 3: []}
    ring_buckets: dict[int, list[float]] = {4: [], 5: [], 6: [], 7: []}
    opener = gzip.open if pairs_path.endswith(".gz") else open
    with opener(pairs_path, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                break
            if not line.strip():
                continue
            rec = json.loads(line)
            for p in rec.get("planes") or []:
                ptype = int(p["type"])
                # Convert upstream pairs sign to authoritative trainer sign
                tau_dft = float(wrap_deg(-float(p["tau_d"])))
                if ptype in buckets:
                    buckets[ptype].append(tau_dft)
                elif ptype == PLANE_RING:
                    rsize = int(p.get("ring_size", 0))
                    if rsize in ring_buckets:
                        ring_buckets[rsize].append(abs(tau_dft))

    report: dict[str, Any] = {}
    for ptype, vals in buckets.items():
        name = PLANE_TYPE_NAMES[ptype]
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size == 0:
            report[name] = {"n": 0}
            continue
        hist, edges = np.histogram(arr, bins=360, range=(-180.0, 180.0))
        report[name] = {
            "n": int(arr.size),
            "hist_peak_deg": float((edges[:-1] + 0.5)[hist.argmax()]),
            "abs_mean_deg": round(float(np.abs(arr).mean()), 2),
        }
    report["ring"] = {
        str(size): {
            "n": len(vals),
            "empirical_mag_mean_deg": round(float(np.mean(vals)), 2) if vals else None,
            "empirical_mag_p50_deg": round(float(np.median(vals)), 2) if vals else None,
        }
        for size, vals in ring_buckets.items()
    }
    if out_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
    return report


def audit_anchor_distance_vs_tau(
    cache_dir: str,
    plan_dir: str,
    *,
    limit: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Pure-NumPy audit of anchor distance ``|p_a - p_d|`` vs dihedral ``tau``."""
    ca = load_cache_arrays(cache_dir)
    pa = load_plan_arrays(plan_dir)
    try:
        n_mol = len(ca["atom_offsets"]) - 1
        if limit is not None:
            n_mol = min(n_mol, limit)

        recs: dict[int, tuple[list[float], list[float], list[float]]] = {
            t: ([], [], []) for t in (PLANE_CONJ, PLANE_SPSP, PLANE_SP2SP3)
        }
        for row in range(n_mol):
            a0, a1 = int(ca["atom_offsets"][row]), int(ca["atom_offsets"][row + 1])
            q0, q1 = int(pa["quad_offsets"][row]), int(pa["quad_offsets"][row + 1])
            if q1 == q0:
                continue
            pos = np.asarray(ca["pos"][a0:a1], dtype=np.float64)
            quads = np.asarray(pa["quad_atoms"][q0:q1], dtype=np.int64).reshape(q1 - q0, 4)
            qtype = np.asarray(pa["quad_type"][q0:q1], dtype=np.int64)
            qbasin = np.asarray(pa["quad_basin"][q0:q1], dtype=np.int64)
            qdelta = np.degrees(np.asarray(pa["quad_delta"][q0:q1], dtype=np.float64))

            for j in range(q1 - q0):
                t = int(qtype[j])
                if t not in recs or int(qbasin[j]) <= 0:
                    continue
                tau_r = compute_dihedral_deg(quads[j], pos)
                dist = float(np.linalg.norm(pos[quads[j, 0]] - pos[quads[j, 3]]))
                centers = BASIN_CENTERS_DEG[t]
                tau_d = float(wrap_deg(centers[int(qbasin[j]) - 1] + float(qdelta[j])))
                recs[t][0].append(tau_r)
                recs[t][1].append(dist)
                recs[t][2].append(tau_d)

        bins = np.arange(-180.0, 181.0, 30.0)
        bin_centers = bins[:-1] + 15.0
        summary: dict[str, Any] = {}
        for t in (PLANE_CONJ, PLANE_SPSP, PLANE_SP2SP3):
            name = PLANE_TYPE_NAMES[t]
            tau_arr = np.asarray(recs[t][0], dtype=np.float64)
            dist_arr = np.asarray(recs[t][1], dtype=np.float64)
            dft_arr = np.asarray(recs[t][2], dtype=np.float64)
            if tau_arr.size == 0:
                summary[name] = {"n": 0, "bins": []}
                continue
            idx_r = np.digitize(tau_arr, bins) - 1
            idx_d = np.digitize(dft_arr, bins) - 1
            rows_out = []
            if verbose:
                print(f"\n== {name} (n={len(tau_arr)}) ==")
            for k in range(len(bins) - 1):
                mr = idx_r == k
                md = idx_d == k
                if int(mr.sum()) == 0 and int(md.sum()) == 0:
                    continue
                mean_dist = float(dist_arr[mr].mean()) if np.any(mr) else float("nan")
                entry = {
                    "center_deg": float(bin_centers[k]),
                    "mean_anchor_dist_A": round(mean_dist, 3) if np.isfinite(mean_dist) else None,
                    "rdkit_frac": round(float(mr.mean()), 4),
                    "dft_frac": round(float(md.mean()), 4),
                }
                rows_out.append(entry)
                if verbose and np.any(mr):
                    print(
                        f"  {bin_centers[k]:+6.0f} deg  dist={mean_dist:5.2f} A  "
                        f"rdkit={mr.mean():6.1%}  dft={md.mean():6.1%}"
                    )
            summary[name] = {"n": int(tau_arr.size), "bins": rows_out}
        return summary
    finally:
        close_mmap_dict(ca)
        close_mmap_dict(pa)
