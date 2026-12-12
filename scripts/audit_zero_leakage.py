#!/usr/bin/env python3
"""Standalone Zero-Leakage & Cross-Dataset Decontamination Auditor for chemfix.

Verifies all 5 ICML anti-leakage gates before training or RDKit-only evaluation:
  Gate L1 — QM9 GotenNet Official Split Alignment:
      Maps raw GDB-9 SDF keys (0..133,884) through the 3,054 official ``uncharacterized``
      records (excluded with ``split = -1``) to ``0..130,830`` and asserts 0.00% overlap
      between GotenNet's 110,000 ``seed=1`` training molecules and our val/test splits.
  Gate L2 — Multi-Shard Unique Molecule IDs:
      Verifies concatenated shards (e.g. ``m3d_pairs/train0..6.jsonl.gz``) carry globally
      unique disambiguated IDs with zero train/val/test ID collisions.
  Gate L3 — Zero-Overlap Bemis-Murcko Scaffold OOD Split:
      Asserts ``Scaffolds(train) ∩ Scaffolds(val) == ∅`` and ``Scaffolds(train) ∩ Scaffolds(test) == ∅``.
  Gate L4 — Cross-Dataset Pretraining Decontamination (PCQM4Mv2 -> Molecule3D & QM9):
      Computes exact constitutional SMILES overlap between ``pcq_pairs`` training molecules
      and ``m3d_pairs`` / ``qm9_pairs``, writing ``pcq_decontaminated_mask.npy`` &
      ``decontaminated_mask.npy`` so PCQ-pretrained models (Uni-Mol+, DeMol) evaluate
      with 0.00% cross-dataset label leakage.
  Gate L5 — Strict DFT-Free Evaluation Guard:
      Checks converted caches and flags any ``pos_dft.npy`` presence so evaluation runs
      strictly on DeMol-aligned single-conformer RDKit inputs (num_confs=1, zero MMFF screening)
      unless explicitly invoking Oracle mode.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from chemfix.data.leakage import audit_cache_leakage, audit_raw_data_and_cross_leakage


def render_leakage_markdown(payload: dict[str, Any]) -> str:
    """Render human-readable Markdown summary of raw & cache anti-leakage audits."""
    status_str = "PASS (零泄露校验通过)" if payload.get("ok") else "FAIL (检测到泄露风险)"
    lines: list[str] = [
        "# 数据集零泄露与跨库去污审计报告 (Zero-Leakage & Decontamination Audit)",
        "",
        f"- **总体状态**：**{status_str}**",
        f"- **数据根目录**：`{payload.get('data_root', '-')}`",
        "",
    ]

    raw_sec = payload.get("raw_audit") or {}
    raw_ds = raw_sec.get("datasets") or {}
    if raw_ds:
        lines.extend(
            [
                "## 一、原始配对数据与官方划分防泄露校验 (Raw JSONL Archives)",
                "",
                "| 数据集 | 总记录数 | 唯一键 / 去重键 | Train | Val | Test | 剔除 (`split=-1`) | GotenNet 训练泄露入评测 | 同库评测 SMILES 见于训练 |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for ds_name in ("qm9", "m3d", "pcq"):
            if ds_name not in raw_ds:
                continue
            info = raw_ds[ds_name]
            n_rec = info.get("n_records", 0)
            ukey = info.get(
                "n_disambiguated_unique_keys",
                info.get("n_unique_keys", n_rec),
            )
            ntr = info.get("n_train", info.get("n_train_split", "—"))
            nva = info.get("n_val", info.get("n_paired_val_split", "—"))
            nte = info.get("n_test", 0)
            nex = info.get("n_uncharacterized_excluded", 0)
            gleak = info.get("goten_official_train_leak_into_eval", "—")
            smi_ov = info.get(
                "intra_eval_smiles_in_train",
                info.get(
                    "paired_val_smiles_in_train",
                    f"{info.get('random_val_smiles_in_train', 0)}/{info.get('random_test_smiles_in_train', 0)}",
                ),
            )
            lines.append(
                f"| **{ds_name.upper()}** | {n_rec} | {ukey} | {ntr} | {nva} | {nte} | {nex} | {gleak} | {smi_ov} |"
            )
        lines.append("")

    cross = raw_sec.get("cross_dataset") or {}
    if cross:
        lines.extend(
            [
                "## 二、跨数据集预训练去污掩码审计 (`PCQM4Mv2` → `QM9` / `Molecule3D`)",
                "",
                "| 迁移方向 | 下游总重叠分子数 | 下游测试集总数 | 测试集见于 PCQ 训练数 | 去污后纯净测试集规模 (`decontaminated_mask.npy`) |",
                "| --- | :---: | :---: | :---: | :---: |",
            ]
        )
        if "pcq_vs_qm9" in cross:
            c = cross["pcq_vs_qm9"]
            lines.append(
                f"| `PCQM4Mv2` → `QM9` | {c['qm9_total_in_pcq']} | {c['qm9_test_total']} "
                f"| {c['qm9_test_in_pcq']} | **{c['qm9_test_decontaminated']}** |"
            )
        if "pcq_vs_m3d" in cross:
            c = cross["pcq_vs_m3d"]
            lines.append(
                f"| `PCQM4Mv2` → `Molecule3D` | {c['m3d_total_in_pcq']} ({c['m3d_overlap_pct']}%) "
                f"| {c['m3d_random_test_total']} | {c['m3d_random_test_in_pcq']} "
                f"| **{c['m3d_random_test_decontaminated']}** |"
            )
        lines.append("")

    cache_reps = payload.get("cache_audits") or []
    if cache_reps:
        lines.extend(
            [
                "## 三、已转换二进制缓存与骨架 OOD 零重叠校验 (Converted Caches)",
                "",
                "| 缓存目录 | 划分文件 | 状态 | Train / Val / Test / Excl | 重复 ID | WL 拓扑重叠 (Val/Test) | 骨架重叠 (T∩V / T∩Te / V∩Te) | Goten 泄露 |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for rep in cache_reps:
            c_name = os.path.basename(rep["cache_dir"].rstrip("/\\"))
            st = "PASS" if rep["ok"] else "FAIL"
            cnts = f"{rep['n_train']}/{rep['n_val']}/{rep['n_test']}/{rep['n_excluded']}"
            wls = f"{rep['wl_train_val_overlap']}/{rep['wl_train_test_overlap']}"
            scafs = f"{rep['scaffold_train_val_overlap']}/{rep['scaffold_train_test_overlap']}/{rep['scaffold_val_test_overlap']}"
            gl = f"{rep['goten_train_in_val'] + rep['goten_train_in_test'] + rep['goten_uncharacterized_in_active']}"
            lines.append(
                f"| `{c_name}` | `{rep['split_name']}` | **{st}** | {cnts} | {rep['duplicate_index_ids']} | {wls} | {scafs} | {gl} |"
            )
        lines.append("")

    fails = payload.get("failures") or []
    if fails:
        lines.extend(["## 四、告警与阻断项", ""])
        for f_msg in fails:
            lines.append(f"- **[FAIL]** {f_msg}")
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run zero-leakage and cross-dataset decontamination audit on raw pairs & caches."
    )
    ap.add_argument("--data-root", default="data", help="Root directory containing *_pairs and *_pairs_cache")
    ap.add_argument("--datasets", default="qm9,m3d,pcq", help="Comma-separated dataset tags to audit")
    ap.add_argument("--limit", type=int, default=None, help="Optional per-dataset record limit for fast smoke checks")
    ap.add_argument("--rdkit-canon", action="store_true", help="Canonicalize SMILES via RDKit when installed")
    ap.add_argument("--no-write-masks", action="store_true", help="Read-only mode: do not write decontaminated_mask.npy")
    ap.add_argument("--sanitize-caches", action="store_true", help="Mask constitutional train-eval duplicates to split=-1 in caches")
    ap.add_argument("--skip-raw", action="store_true", help="Audit converted *_pairs_cache directories only")
    ap.add_argument("--out-json", default=None, help="Optional JSON report path")
    ap.add_argument("--out-md", default=None, help="Optional Markdown report path")
    args = ap.parse_args(argv)

    ds_list = [d.strip().lower() for d in args.datasets.split(",") if d.strip()]
    all_ok = True
    failures: list[str] = []

    raw_res: dict[str, Any] = {}
    if not args.skip_raw:
        raw_res = audit_raw_data_and_cross_leakage(
            args.data_root,
            datasets=ds_list,
            limit_per_dataset=args.limit,
            use_rdkit_canon=args.rdkit_canon,
            write_decontaminated_masks=not args.no_write_masks,
            verbose=True,
        )
        if not raw_res.get("ok", True):
            all_ok = False
            failures.extend(raw_res.get("failures", []))

    cache_reports: list[dict[str, Any]] = []
    for ds in ds_list:
        c_dir = os.path.join(args.data_root, f"{ds}_pairs_cache")
        if not os.path.isfile(os.path.join(c_dir, "index.npy")):
            continue
        rep_main = audit_cache_leakage(
            c_dir,
            split_name="split",
            check_goten_qm9=(ds == "qm9"),
            sanitize_in_place=args.sanitize_caches,
            verbose=True,
        )
        cache_reports.append(rep_main.to_dict())
        if not rep_main.ok:
            all_ok = False
            failures.extend(rep_main.failures)

        if os.path.isfile(os.path.join(c_dir, "split_scaffold.npy")):
            rep_scaf = audit_cache_leakage(
                c_dir,
                split_name="split_scaffold",
                strict_scaffold=True,
                strict_topology_dedup=True,
                sanitize_in_place=args.sanitize_caches,
                verbose=True,
            )
            cache_reports.append(rep_scaf.to_dict())
            if not rep_scaf.ok:
                all_ok = False
                failures.extend(rep_scaf.failures)

    payload = {
        "ok": all_ok,
        "data_root": os.path.abspath(args.data_root),
        "datasets": ds_list,
        "raw_audit": raw_res,
        "cache_audits": cache_reports,
        "failures": failures,
    }

    md_text = render_leakage_markdown(payload)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)) or ".", exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(md_text)

    print(
        f"[audit-zero-leakage] OVERALL={'PASS' if all_ok else 'FAIL'} "
        f"(caches_checked={len(cache_reports)}, failures={len(failures)})",
        flush=True,
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
