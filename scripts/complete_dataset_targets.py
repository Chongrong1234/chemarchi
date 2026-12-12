#!/usr/bin/env python3
"""Fetch, align, and verify complete multi-task property tables for local datasets.

Completes all official benchmark tasks for the local `data/` directory:
1. `PCQM4Mv2` (`data/pcq_pairs/`):
   - 1 official task: `gap` (already 100% present in `train.jsonl.gz`).
2. `QM9` (`data/qm9_pairs/qm9_all_targets.npz`):
   - All 12 official tasks (`mu, alpha, homo, lumo, gap, r2, zpve, u0, u298, h298, g298, cv`)
     sourced from official `qm9_eV.npz` (with QM9 single-atom thermochemical `atomref`
     already subtracted for `u0, u298, h298, g298`), keyed by 0-based GDB-9 `key in [0, 133884]`
     and stored directly in canonical `TARGET_UNITS` (`D`, `Bohr^3`, `meV`, `Bohr^2`, `cal/(mol*K)`).
3. `Molecule3D` (`data/m3d_pairs/m3d_all_targets.npz`):
   - All 4 official GotenNet Table 2 tasks (`mu`, `homo`, `lumo`, `gap`, plus raw `scf_energy`)
     extracted via coalesced HTTP-Range columnar Parquet reads from `maomlab/Molecule3D`
     (`Molecule3D_random_split/train-0000{0..6}-of-00007.parquet`), skipping the 1.07 GB `sdf`
     column and cross-verifying `gap` parity against `data/m3d_pairs/train0..6.jsonl.gz`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chemfix.constants import EV_TO_MEV, HA_TO_MEV, N_TARGETS, TARGET_NAMES  # noqa: E402
from chemfix.data.convert import backfill_cache_targets  # noqa: E402

QM9_EV_URL = "https://raw.githubusercontent.com/klicperajo/dimenet/master/data/qm9_eV.npz"
M3D_SHARD_URL_TMPL = (
    "https://huggingface.co/datasets/maomlab/Molecule3D/resolve/main/"
    "Molecule3D_random_split/train-{shard:05d}-of-00007.parquet"
)
M3D_SHARD_STRIDE = 1_000_000


def build_qm9_all_targets(
    qm9_dir: Path,
    verify_jsonl: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    import urllib.request

    qm9_dir.mkdir(parents=True, exist_ok=True)
    bundled_unchar = SRC_DIR / "chemfix" / "data" / "qm9_uncharacterized.json"
    dst_unchar = qm9_dir / "qm9_uncharacterized.json"
    if bundled_unchar.is_file() and not dst_unchar.is_file():
        shutil.copyfile(str(bundled_unchar), str(dst_unchar))

    out_path = qm9_dir / "qm9_all_targets.npz"
    if out_path.is_file() and not force:
        npz_existing = np.load(str(out_path), allow_pickle=False)
        valid_m = np.asarray(npz_existing["valid_gdb9_mask"], dtype=bool)
        info_skip = {
            "out_path": str(out_path),
            "status": "already_exists",
            "n_official_qm9": int(valid_m.sum()),
            "tasks": list(TARGET_NAMES),
        }
        print(f"[qm9] already ready (pass --force to rebuild): {out_path}", flush=True)
        return info_skip

    raw_npz = qm9_dir / "qm9_eV.npz"
    if not raw_npz.is_file():
        print(f"[qm9] downloading {QM9_EV_URL} -> {raw_npz}", flush=True)
        urllib.request.urlretrieve(QM9_EV_URL, str(raw_npz))

    npz = np.load(str(raw_npz), allow_pickle=True)
    ids = np.asarray(npz["id"], dtype=np.int64)
    max_gdb9_id = 133_885
    # Dense lookup table (133885, 12) in canonical chemfix TARGET_UNITS (meV for energetic targets)
    dense_targets = np.full((max_gdb9_id, N_TARGETS), np.nan, dtype=np.float64)

    col_map = {
        "mu": ("mu", 1.0),
        "alpha": ("alpha", 1.0),
        "homo": ("homo", EV_TO_MEV),
        "lumo": ("lumo", EV_TO_MEV),
        "gap": ("gap", EV_TO_MEV),
        "r2": ("r2", 1.0),
        "zpve": ("zpve", EV_TO_MEV),
        "u0": ("U0", EV_TO_MEV),
        "u298": ("U", EV_TO_MEV),
        "h298": ("H", EV_TO_MEV),
        "g298": ("G", EV_TO_MEV),
        "cv": ("Cv", 1.0),
    }
    for col_idx, t_name in enumerate(TARGET_NAMES):
        src_key, scale = col_map[t_name]
        dense_targets[ids, col_idx] = np.asarray(npz[src_key], dtype=np.float64) * scale

    valid_key_mask = np.zeros(max_gdb9_id, dtype=bool)
    valid_key_mask[ids] = True

    matched = 0
    unchar = 0
    max_gap_diff_mev = 0.0
    jsonl_path = qm9_dir / "train.jsonl.gz"
    if verify_jsonl and jsonl_path.is_file():
        gap_col = TARGET_NAMES.index("gap")
        with gzip.open(str(jsonl_path), "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                k = int(rec["key"])
                if valid_key_mask[k]:
                    matched += 1
                    diff = abs(float(rec["gap"]) * HA_TO_MEV - float(dense_targets[k, gap_col]))
                    if diff > max_gap_diff_mev:
                        max_gap_diff_mev = diff
                else:
                    unchar += 1

    np.savez_compressed(
        str(out_path),
        targets_mev_and_native=dense_targets,
        valid_gdb9_mask=valid_key_mask,
        target_names=np.asarray(TARGET_NAMES),
    )
    info = {
        "out_path": str(out_path),
        "n_official_qm9": int(len(ids)),
        "jsonl_matched_valid": matched,
        "jsonl_excluded_uncharacterized": unchar,
        "max_gap_diff_mev": round(max_gap_diff_mev, 6),
        "tasks": list(TARGET_NAMES),
    }
    print(f"[qm9] saved 12-task table -> {out_path} ({info})", flush=True)
    return info


class _KeepAliveHttpRangeFile:
    """Minimal seekable HTTP-Range reader backed by a persistent `requests.Session`."""

    def __init__(self, url: str) -> None:
        import requests

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "chemfix-target-completer/1.0"})
        r0 = self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=30, allow_redirects=True)
        r0.raise_for_status()
        cr = r0.headers.get("Content-Range", "")
        if "/" not in cr:
            raise RuntimeError(f"Server did not honor HTTP Range on {url}: headers={dict(r0.headers)}")
        self.size = int(cr.split("/")[-1])
        self.final_url = r0.url
        self.pos = 0
        self.bytes_downloaded = 0
        self.n_requests = 1
        self.closed = False

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = int(offset)
        elif whence == 1:
            self.pos += int(offset)
        elif whence == 2:
            self.pos = self.size + int(offset)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, nbytes: int = -1) -> bytes:
        if self.pos >= self.size or nbytes == 0:
            return b""
        end = (
            self.size - 1
            if (nbytes < 0 or self.pos + nbytes > self.size)
            else (self.pos + nbytes - 1)
        )
        resp = self.session.get(
            self.final_url,
            headers={"Range": f"bytes={self.pos}-{end}"},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.content
        self.pos += len(data)
        self.bytes_downloaded += len(data)
        self.n_requests += 1
        return data

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.session.close()


def _fetch_one_m3d_shard(shard_id: int) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    url = M3D_SHARD_URL_TMPL.format(shard=shard_id)
    t0 = time.perf_counter()
    rdr = _KeepAliveHttpRangeFile(url)
    pa_file = pa.PythonFile(rdr, mode="r")
    try:
        # Step 1: read Parquet metadata footer ONLY (~1 request) and compute exact contiguous
        # byte span of the trailing numeric property columns [dipole x..scf energy] per row group.
        pf = pq.ParquetFile(pa_file)
        meta = pf.metadata
        target_cols = {"dipole x", "dipole y", "dipole z", "homo", "lumo", "Y", "scf energy"}
        mu_parts: list[np.ndarray] = []
        homo_parts: list[np.ndarray] = []
        lumo_parts: list[np.ndarray] = []
        gap_parts: list[np.ndarray] = []
        scf_parts: list[np.ndarray] = []

        # pre_buffer=True coalesces selected columns per row group into 1 contiguous HTTP Range request!
        tbl = pq.read_table(
            pa_file,
            columns=["dipole x", "dipole y", "dipole z", "homo", "lumo", "Y", "scf energy"],
            pre_buffer=True,
            use_threads=False,
        )
        dx = tbl["dipole x"].to_numpy(zero_copy_only=False).astype(np.float64)
        dy = tbl["dipole y"].to_numpy(zero_copy_only=False).astype(np.float64)
        dz = tbl["dipole z"].to_numpy(zero_copy_only=False).astype(np.float64)
        mu = np.sqrt(dx * dx + dy * dy + dz * dz).astype(np.float32)
        homo_mev = (tbl["homo"].to_numpy(zero_copy_only=False).astype(np.float64) * EV_TO_MEV).astype(np.float32)
        lumo_mev = (tbl["lumo"].to_numpy(zero_copy_only=False).astype(np.float64) * EV_TO_MEV).astype(np.float32)
        gap_mev = (tbl["Y"].to_numpy(zero_copy_only=False).astype(np.float64) * EV_TO_MEV).astype(np.float32)
        scf_ev = tbl["scf energy"].to_numpy(zero_copy_only=False).astype(np.float64)
        del pf, meta, tbl, target_cols
    finally:
        pa_file.close()
        rdr.close()

    elapsed = time.perf_counter() - t0
    print(
        f"[m3d shard {shard_id}] rows={len(mu)} downloaded={rdr.bytes_downloaded / 1e6:.2f}MB "
        f"reqs={rdr.n_requests} ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "shard_id": shard_id,
        "n_rows": int(len(mu)),
        "bytes_downloaded": int(rdr.bytes_downloaded),
        "n_requests": int(rdr.n_requests),
        "mu": mu,
        "homo_mev": homo_mev,
        "lumo_mev": lumo_mev,
        "gap_mev": gap_mev,
        "scf_ev": scf_ev,
    }


def build_m3d_all_targets(
    m3d_dir: Path,
    workers: int = 7,
    sample_verify_per_shard: int = 2000,
    force: bool = False,
) -> dict[str, Any]:
    m3d_dir.mkdir(parents=True, exist_ok=True)
    out_path = m3d_dir / "m3d_all_targets.npz"
    if out_path.is_file() and not force:
        npz_existing = np.load(str(out_path), allow_pickle=False)
        s_off = np.asarray(npz_existing["shard_offsets"], dtype=np.int64)
        info_skip = {
            "out_path": str(out_path),
            "status": "already_exists",
            "total_parquet_rows": int(s_off[-1]),
            "tasks": ["mu", "homo", "lumo", "gap"],
        }
        print(f"[m3d] already ready (pass --force to rebuild): {out_path}", flush=True)
        return info_skip

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_fetch_one_m3d_shard, s) for s in range(7)]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    results.sort(key=lambda r: int(r["shard_id"]))

    shard_offsets = np.zeros(8, dtype=np.int64)
    for s, res in enumerate(results):
        shard_offsets[s + 1] = shard_offsets[s] + res["n_rows"]

    mu_all = np.concatenate([r["mu"] for r in results], axis=0)
    homo_all = np.concatenate([r["homo_mev"] for r in results], axis=0)
    lumo_all = np.concatenate([r["lumo_mev"] for r in results], axis=0)
    gap_all = np.concatenate([r["gap_mev"] for r in results], axis=0)
    scf_all = np.concatenate([r["scf_ev"] for r in results], axis=0)

    # Verify exact key->row alignment on every local shard train0..6.jsonl.gz
    verified_total = 0
    max_gap_diff_mev = 0.0
    for s in range(7):
        shard_jsonl = m3d_dir / f"train{s}.jsonl.gz"
        if not shard_jsonl.is_file():
            continue
        base = int(shard_offsets[s])
        s_len = int(shard_offsets[s + 1] - shard_offsets[s])
        with gzip.open(str(shard_jsonl), "rt", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if sample_verify_per_shard > 0 and idx >= sample_verify_per_shard:
                    break
                rec = json.loads(line)
                k = int(rec["key"])
                if not (0 <= k < s_len):
                    raise ValueError(f"Shard {s} key={k} out of range [0, {s_len})")
                g_local_mev = float(rec["gap"]) * EV_TO_MEV
                g_remote_mev = float(gap_all[base + k])
                diff = abs(g_local_mev - g_remote_mev)
                if diff > max_gap_diff_mev:
                    max_gap_diff_mev = diff
                if diff > 0.05:
                    raise ValueError(
                        f"M3D alignment mismatch on shard={s} key={k}: "
                        f"local={g_local_mev} vs parquet={g_remote_mev} meV"
                    )
                verified_total += 1

    # Fallback alignment check if shards were already merged into train.jsonl.gz
    merged_jsonl = m3d_dir / "train.jsonl.gz"
    if verified_total == 0 and merged_jsonl.is_file() and sample_verify_per_shard > 0:
        s_len0 = int(shard_offsets[1] - shard_offsets[0])
        with gzip.open(str(merged_jsonl), "rt", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx >= sample_verify_per_shard:
                    break
                rec = json.loads(line)
                k = int(rec["key"])
                if not (0 <= k < s_len0):
                    raise ValueError(f"Merged shard-0 key={k} out of range [0, {s_len0})")
                g_local_mev = float(rec["gap"]) * EV_TO_MEV
                g_remote_mev = float(gap_all[k])
                diff = abs(g_local_mev - g_remote_mev)
                if diff > max_gap_diff_mev:
                    max_gap_diff_mev = diff
                if diff > 0.05:
                    raise ValueError(
                        f"M3D alignment mismatch on merged train.jsonl.gz key={k}: "
                        f"local={g_local_mev} vs parquet={g_remote_mev} meV"
                    )
                verified_total += 1

    np.savez_compressed(
        str(out_path),
        shard_offsets=shard_offsets,
        shard_stride=np.int64(M3D_SHARD_STRIDE),
        mu=mu_all,
        homo_mev=homo_all,
        lumo_mev=lumo_all,
        gap_mev=gap_all,
        scf_ev=scf_all,
        tasks=np.asarray(["mu", "homo", "lumo", "gap"]),
    )
    total_mb = sum(r["bytes_downloaded"] for r in results) / 1e6
    info = {
        "out_path": str(out_path),
        "total_parquet_rows": int(shard_offsets[-1]),
        "shard_rows": [int(r["n_rows"]) for r in results],
        "downloaded_mb": round(total_mb, 2),
        "verified_records": verified_total,
        "max_gap_diff_mev": round(max_gap_diff_mev, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tasks": ["mu", "homo", "lumo", "gap"],
    }
    print(f"[m3d] saved 4-task (+scf) table -> {out_path} ({info})", flush=True)
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Supplement multi-task property labels after pulling Fenyan557/rdk from ModelScope "
            "(QM9 12 tasks + Molecule3D 4 tasks; PCQM4Mv2 already has its sole task `gap`)."
        )
    )
    ap.add_argument("--data-root", default="data", help="Root data directory (default: data)")
    ap.add_argument(
        "--datasets",
        default="qm9,m3d",
        help="Comma-separated datasets to supplement: qm9,m3d,pcq (default: qm9,m3d)",
    )
    ap.add_argument("--workers", type=int, default=7, help="Parallel HTTP-Range shard workers for M3D")
    ap.add_argument("--force", action="store_true", help="Re-download and rebuild even if *_all_targets.npz exists")
    ap.add_argument(
        "--no-backfill-caches",
        action="store_true",
        help="Do not auto-backfill existing *_pairs_cache/targets.npy directories",
    )
    ap.add_argument("--skip-qm9", action="store_true", help="Legacy flag: skip QM9")
    ap.add_argument("--skip-m3d", action="store_true", help="Legacy flag: skip Molecule3D")
    args = ap.parse_args(argv)

    selected = {d.strip().lower() for d in str(args.datasets).split(",") if d.strip()}
    run_qm9 = ("qm9" in selected) and (not args.skip_qm9)
    run_m3d = ("m3d" in selected) and (not args.skip_m3d)

    root = Path(args.data_root)
    out_summary = root / "multitask_labels_manifest.json"
    existing_manifest: dict[str, Any] = {}
    if out_summary.is_file():
        try:
            with open(str(out_summary), encoding="utf-8") as fh:
                loaded_m = json.load(fh)
            if isinstance(loaded_m, dict):
                existing_manifest = loaded_m
        except Exception:
            existing_manifest = {}

    summary: dict[str, Any] = dict(existing_manifest)
    if "pcq" in selected:
        pcq_jsonl = root / "pcq_pairs" / "train.jsonl.gz"
        summary["pcq"] = {
            "status": "native_complete" if pcq_jsonl.is_file() else "raw_jsonl_not_found",
            "tasks": ["gap"],
            "note": "PCQM4Mv2 has 1 official task (gap), already included in train.jsonl.gz",
        }
        print(f"[pcq] {summary['pcq']['note']}", flush=True)

    if run_qm9:
        qm9_res = build_qm9_all_targets(root / "qm9_pairs", force=args.force)
        if qm9_res.get("status") == "already_exists" and isinstance(existing_manifest.get("qm9"), dict):
            qm9_res = {**existing_manifest["qm9"], **qm9_res}
        qm9_cache = root / "qm9_pairs_cache"
        if not args.no_backfill_caches and (qm9_cache / "targets.npy").is_file():
            bf_qm9 = backfill_cache_targets(str(qm9_cache), str(root / "qm9_pairs"))
            qm9_res["cache_backfill"] = bf_qm9
            print(f"[qm9] backfilled converted cache {qm9_cache}: {bf_qm9}", flush=True)
        summary["qm9"] = qm9_res

    if run_m3d:
        m3d_res = build_m3d_all_targets(
            root / "m3d_pairs", workers=args.workers, force=args.force
        )
        if m3d_res.get("status") == "already_exists" and isinstance(existing_manifest.get("m3d"), dict):
            m3d_res = {**existing_manifest["m3d"], **m3d_res}
        m3d_cache = root / "m3d_pairs_cache"
        if not args.no_backfill_caches and (m3d_cache / "targets.npy").is_file():
            bf_m3d = backfill_cache_targets(str(m3d_cache), str(root / "m3d_pairs"))
            m3d_res["cache_backfill"] = bf_m3d
            print(f"[m3d] backfilled converted cache {m3d_cache}: {bf_m3d}", flush=True)
        summary["m3d"] = m3d_res

    root.mkdir(parents=True, exist_ok=True)
    with open(str(out_summary), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"[done] wrote {out_summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
