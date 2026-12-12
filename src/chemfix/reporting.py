"""Automated experiment suite aggregator: generates Main Table (MD/CSV/JSON).

Zero PyTorch dependency so reports can be rendered on any machine or login node
incrementally as individual experiment arms complete.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ArmRecord:
    """Normalized metrics and metadata extracted from one completed run directory."""

    arm_id: str
    role: str                 # "baseline" | "main" | "oracle" | "ablation"
    track: str                # "demol" | "goten"
    dataset: str              # "pcq" | "m3d" | "qm9" | "custom"
    head_type: str            # "basin" | "cont" | "none"
    n_rounds: int
    steps: int
    eval_split: str
    n_eval: int
    gap_mae_mev: float | None
    r0_gap_mae_mev: float | None
    self_gain_mev: float | None
    net_gain_vs_r0_mev: float | None = None
    tax_recovered_pct: float | None = None
    tau_conj_deg: float | None = None
    tau_spsp_deg: float | None = None
    tau_sp2sp3_deg: float | None = None
    tau_ring_deg: float | None = None
    tau_all_deg: float | None = None
    net_tau_all_gain_deg: float | None = None
    dir_conf: float | None = None
    dtau_per_round_str: str = "-"
    status: str = "completed"
    notes: str = ""


def _infer_arm_metadata(arm_id: str, cfg: Mapping[str, Any]) -> tuple[str, str, str]:
    """Infer ``(role, dataset, notes)`` from explicit manifest/config tags or arm directory name."""
    meta = cfg.get("suite_meta", {}) if isinstance(cfg, Mapping) else {}
    role = str(meta.get("role", ""))
    dataset = str(meta.get("dataset", ""))
    notes = str(meta.get("notes", ""))

    low = arm_id.lower()
    if not dataset:
        for ds in ("pcq", "m3d", "qm9"):
            if ds in low:
                dataset = ds
                break
        else:
            dataset = "custom"

    n_rounds = int(cfg.get("refine", {}).get("n_rounds", 3))
    enabled = bool(cfg.get("refine", {}).get("enabled", True))
    eff_rounds = n_rounds if enabled else 0

    if not role:
        if "oracle" in low or "dft" in low:
            role = "oracle"
        elif low.startswith("e2") or "ablat" in low:
            role = "ablation"
        elif eff_rounds == 0 or low.startswith("e0"):
            role = "baseline"
        else:
            role = "main"

    if not notes:
        refine = cfg.get("refine", {})
        loss = cfg.get("loss", {})
        demol = cfg.get("demol", {})
        tags: list[str] = []
        if role == "oracle":
            tags.append("DFT Oracle")
        elif eff_rounds == 0:
            tags.append("R=0 baseline")
        else:
            tags.append(f"R={eff_rounds} {refine.get('head_type', 'basin')}")
        if float(loss.get("w_clash", 0.05)) == 0.0 and eff_rounds > 0:
            tags.append("w_clash=0")
        if bool(refine.get("detach_inter_rounds", False)) and eff_rounds > 0:
            tags.append("detach_rounds")
        if cfg.get("train", {}).get("track") == "demol":
            if not bool(demol.get("tors_dual_channel", True)):
                tags.append("single_cos_tors")
            if not bool(demol.get("bond_ic_feats", True)):
                tags.append("no_bond_ic")
        notes = ", ".join(tags)

    return role, dataset, notes


def load_arm_record(
    run_dir: str,
    arm_id: str | None = None,
    *,
    include_in_progress: bool = True,
) -> ArmRecord | None:
    """Load ``config.json`` + ``final_metrics.json`` (or ``progress_metrics.json``) from ``run_dir``."""
    config_path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(config_path):
        return None

    final_path = os.path.join(run_dir, "final_metrics.json")
    prog_path = os.path.join(run_dir, "progress_metrics.json")
    if os.path.isfile(final_path):
        metrics_path = final_path
        status = "completed"
    elif include_in_progress and os.path.isfile(prog_path):
        metrics_path = prog_path
        status = "in_progress"
    else:
        return None

    with open(config_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    with open(metrics_path, encoding="utf-8") as fh:
        fin = json.load(fh)

    name = arm_id or os.path.basename(os.path.abspath(run_dir))
    role, dataset, notes = _infer_arm_metadata(name, cfg)
    if status == "in_progress":
        notes = f"{notes} [进行中]".strip()
    track = str(cfg.get("train", {}).get("track", "demol"))
    enabled = bool(cfg.get("refine", {}).get("enabled", True))
    n_rounds = int(cfg.get("refine", {}).get("n_rounds", 3)) if enabled else 0
    head_type = str(cfg.get("refine", {}).get("head_type", "basin")) if n_rounds > 0 else "none"

    splits = fin.get("splits", {})
    # QM9 traditionally reports on test; PCQ reports on val (official valid); fall back gracefully
    preferred_split = "test" if (dataset in ("qm9", "m3d") and "test" in splits) else "val"
    if preferred_split not in splits and splits:
        preferred_split = next(iter(splits.keys()))
    sp = splits.get(preferred_split, {})

    mae_map = sp.get("mae") or {}
    gap_mae = (
        float(mae_map["gap"])
        if "gap" in mae_map
        else (float(next(iter(mae_map.values()))) if mae_map else None)
    )

    r0_map = sp.get("r0_mae") or {}
    r0_gap = (
        float(r0_map["gap"])
        if "gap" in r0_map
        else (float(next(iter(r0_map.values()))) if r0_map else None)
    )
    self_gain = (gap_mae - r0_gap) if (gap_mae is not None and r0_gap is not None) else None

    tau_map = sp.get("tau_err_deg_by_type") or {}
    dtau_list = sp.get("dtau_deg_per_round") or []
    dtau_str = "/".join(f"{float(d):.2f}" for d in dtau_list) if dtau_list else "-"

    return ArmRecord(
        arm_id=name,
        role=role,
        track=track,
        dataset=dataset,
        head_type=head_type,
        n_rounds=n_rounds,
        steps=int(fin.get("steps", 0)),
        eval_split=preferred_split,
        n_eval=int(sp.get("n", 0)),
        gap_mae_mev=gap_mae,
        r0_gap_mae_mev=r0_gap,
        self_gain_mev=self_gain,
        tau_conj_deg=_opt_float(tau_map.get("conj")),
        tau_spsp_deg=_opt_float(tau_map.get("spsp")),
        tau_sp2sp3_deg=_opt_float(tau_map.get("sp2sp3")),
        tau_ring_deg=_opt_float(tau_map.get("ring")),
        tau_all_deg=_opt_float(tau_map.get("all")),
        dir_conf=_opt_float(sp.get("dir_conf")) if n_rounds > 0 else None,
        dtau_per_round_str=dtau_str,
        status=status,
        notes=notes,
    )


def _opt_float(val: Any) -> float | None:
    return float(val) if val is not None else None


def _fmt_f(val: float | None, digits: int = 2, signed: bool = False) -> str:
    if val is None:
        return "—"
    fmt = f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"
    return fmt


def summarize_experiment_suite(
    exp_root: str,
    *,
    oracle_mae_overrides: Mapping[str, float] | None = None,
    out_md: str | None = None,
    out_csv: str | None = None,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Scan ``exp_root`` subdirectories, pair baselines, and render Main & Ablation Tables."""
    if not os.path.isdir(exp_root):
        raise FileNotFoundError(f"Experiment suite root does not exist: {exp_root}")

    records: list[ArmRecord] = []
    for entry in sorted(os.listdir(exp_root)):
        sub_dir = os.path.join(exp_root, entry)
        if os.path.isdir(sub_dir):
            rec = load_arm_record(sub_dir, arm_id=entry)
            if rec is not None:
                records.append(rec)

    # Index R=0 baselines and DFT Oracles by (track, dataset)
    baselines: dict[tuple[str, str], ArmRecord] = {}
    oracles: dict[tuple[str, str], float] = {}
    for key, val in (oracle_mae_overrides or {}).items():
        # Supports "demol:pcq=91.4" or "pcq=91.4" (applies to both tracks for that dataset)
        if ":" in key:
            tr, ds = key.split(":", 1)
            oracles[(tr.strip(), ds.strip())] = float(val)
        else:
            for tr in ("demol", "goten"):
                oracles[(tr, key.strip())] = float(val)

    for rec in records:
        if rec.role == "baseline" and rec.n_rounds == 0:
            baselines[(rec.track, rec.dataset)] = rec
        elif rec.role == "oracle" and rec.gap_mae_mev is not None:
            oracles[(rec.track, rec.dataset)] = rec.gap_mae_mev

    # Compute cross-arm deltas (R>0 vs R=0) and Conformational Tax Recovery %
    for rec in records:
        base = baselines.get((rec.track, rec.dataset))
        if base is not None and rec.arm_id != base.arm_id and rec.role != "oracle":
            if rec.gap_mae_mev is not None and base.gap_mae_mev is not None:
                rec.net_gain_vs_r0_mev = rec.gap_mae_mev - base.gap_mae_mev
                oracle_mae = oracles.get((rec.track, rec.dataset))
                if oracle_mae is not None:
                    total_tax = base.gap_mae_mev - oracle_mae
                    if total_tax > 1e-6:
                        rec.tax_recovered_pct = (
                            (base.gap_mae_mev - rec.gap_mae_mev) / total_tax * 100.0
                        )
            if rec.tau_all_deg is not None and base.tau_all_deg is not None:
                rec.net_tau_all_gain_deg = rec.tau_all_deg - base.tau_all_deg

    # Evaluate pre-registered Three-Gate Verdicts for each (track, dataset) main pair
    verdicts: list[dict[str, Any]] = []
    for rec in records:
        if rec.role != "main":
            continue
        base = baselines.get((rec.track, rec.dataset))
        if base is None:
            verdicts.append(
                {
                    "track": rec.track,
                    "dataset": rec.dataset,
                    "main_arm": rec.arm_id,
                    "baseline_arm": None,
                    "verdict": "待 R=0 对照臂完成 (Pending R=0 Baseline)",
                }
            )
            continue
        geom_pass = (
            rec.net_tau_all_gain_deg is not None and rec.net_tau_all_gain_deg < -0.5
        )
        task_pass = (
            rec.net_gain_vs_r0_mev is not None and rec.net_gain_vs_r0_mev < -0.5
        )
        if geom_pass and task_pass:
            verdict = "路线成立 (Route Validated: Task + Mechanism + Geometry Gates Passed)"
        elif geom_pass and not task_pass:
            verdict = "表示侧主导 (Representation-Dominated: Geometry Fixed, Gap Invariant)"
        else:
            verdict = "未过门 (Gates Not Passed at Current Budget)"
        verdicts.append(
            {
                "track": rec.track,
                "dataset": rec.dataset,
                "main_arm": rec.arm_id,
                "baseline_arm": base.arm_id,
                "net_gain_mev": rec.net_gain_vs_r0_mev,
                "net_tau_all_gain_deg": rec.net_tau_all_gain_deg,
                "tax_recovered_pct": rec.tax_recovered_pct,
                "verdict": verdict,
            }
        )

    role_order = {"oracle": 0, "baseline": 1, "main": 2, "ablation": 3}
    track_order = {"demol": 0, "goten": 1}
    ds_order = {"pcq": 0, "m3d": 1, "qm9": 2, "custom": 3}
    records.sort(
        key=lambda r: (
            track_order.get(r.track, 9),
            ds_order.get(r.dataset, 9),
            role_order.get(r.role, 9),
            r.arm_id,
        )
    )

    md_text = _render_markdown_report(records, verdicts)

    md_path = out_md or os.path.join(exp_root, "main_table.md")
    csv_path = out_csv or os.path.join(exp_root, "main_table.csv")
    json_path = out_json or os.path.join(exp_root, "main_table.json")

    os.makedirs(os.path.dirname(os.path.abspath(md_path)) or ".", exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md_text)

    _write_csv_report(records, csv_path)

    payload = {
        "exp_root": os.path.abspath(exp_root),
        "n_completed_arms": len(records),
        "verdicts": verdicts,
        "arms": [asdict(r) for r in records],
        "markdown_path": os.path.abspath(md_path),
        "csv_path": os.path.abspath(csv_path),
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    return {**payload, "markdown": md_text}


def _render_markdown_report(records: list[ArmRecord], verdicts: list[dict[str, Any]]) -> str:
    main_rows = [r for r in records if r.role in ("oracle", "baseline", "main")]
    ablat_pairs = {(r.track, r.dataset) for r in records if r.role == "ablation"}
    ablat_rows = [
        r
        for r in records
        if r.role == "ablation" or (r.role == "main" and (r.track, r.dataset) in ablat_pairs)
    ]

    lines: list[str] = [
        "# 全量构象修复实验主表报告 (Automated Experiment Suite Report)",
        "",
        "## 表 1：双轨全量主实验表（任务门 + 机制门 + 逐成分几何门）",
        "",
        "| 实验臂 (Arm) | 轨道 (Track) | 数据集 | 轮数 $R$ | 步数 | Gap MAE ↓ (meV) | 相对 $R=0$ 净收益 ↓ (meV) | 同模型 `r0→rR` ↓ (meV) | 构象税消除率 ↑ (%) | ① `conj` ↓ (°) | ② `spsp` ↓ (°) | ③ `sp2sp3` ↓ (°) | ④ `ring` ↓ (°) | 全平面 `all` ↓ (°) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    if not main_rows:
        lines.append("| *(暂无已完成的主表实验臂)* | — | — | — | — | — | — | — | — | — | — | — | — | — |")
    else:
        for r in main_rows:
            self_str = (
                f"{r.r0_gap_mae_mev:.2f} → {r.gap_mae_mev:.2f} ({r.self_gain_mev:+.2f})"
                if (r.r0_gap_mae_mev is not None and r.gap_mae_mev is not None and r.self_gain_mev is not None)
                else "—"
            )
            tax_str = f"{r.tax_recovered_pct:.1f}%" if r.tax_recovered_pct is not None else "—"
            bold = "**" if r.role == "main" else ""
            step_str = f"{r.steps}*" if r.status == "in_progress" else str(r.steps)
            lines.append(
                f"| {bold}`{r.arm_id}`{bold} | {r.track} | {r.dataset.upper()} ({r.eval_split}) "
                f"| {r.n_rounds} | {step_str} "
                f"| {bold}{_fmt_f(r.gap_mae_mev)}{bold} "
                f"| {bold}{_fmt_f(r.net_gain_vs_r0_mev, signed=True)}{bold} "
                f"| {self_str} | {tax_str} "
                f"| {_fmt_f(r.tau_conj_deg)} | {_fmt_f(r.tau_spsp_deg)} "
                f"| {_fmt_f(r.tau_sp2sp3_deg)} | {_fmt_f(r.tau_ring_deg)} "
                f"| {bold}{_fmt_f(r.tau_all_deg)}{bold} |"
            )

    if any(r.role == "ablation" for r in records):
        lines.extend(
            [
                "",
                "## 表 2：核心机制消融副表（Ablation Study）",
                "",
                "| 实验臂 (Arm) | 轨道 | 数据集 | 配置说明 | Gap MAE ↓ (meV) | 相对 $R=0$ 净收益 (meV) | 全平面 `all` ↓ (°) | 逐轮 $|\\Delta\\tau|$ (°) | 方向置信度 `dir_conf` |",
                "| --- | :---: | :---: | --- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in ablat_rows:
            lines.append(
                f"| `{r.arm_id}` | {r.track} | {r.dataset.upper()} | {r.notes} "
                f"| {_fmt_f(r.gap_mae_mev)} | {_fmt_f(r.net_gain_vs_r0_mev, signed=True)} "
                f"| {_fmt_f(r.tau_all_deg)} | {r.dtau_per_round_str} "
                f"| {_fmt_f(r.dir_conf, digits=3)} |"
            )

    if verdicts:
        lines.extend(["", "## 预注册三门自动判读 (Pre-Registered Gate Verdicts)", ""])
        for v in verdicts:
            gain_s = _fmt_f(v.get("net_gain_mev"), signed=True)
            tau_s = _fmt_f(v.get("net_tau_all_gain_deg"), signed=True)
            lines.append(
                f"- **{v['track'].upper()} × {v['dataset'].upper()}** "
                f"(`{v['main_arm']}` vs `{v['baseline_arm'] or 'N/A'}`): "
                f"$\\Delta\\text{{MAE}} = {gain_s}\\text{{ meV}}$, "
                f"$\\Delta\\tau_{{\\text{{all}}}} = {tau_s}^\\circ$ → **{v['verdict']}**"
            )

    lines.append("")
    return "\n".join(lines)


def _write_csv_report(records: list[ArmRecord], csv_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)) or ".", exist_ok=True)
    fieldnames = [
        "arm_id",
        "role",
        "track",
        "dataset",
        "head_type",
        "n_rounds",
        "steps",
        "eval_split",
        "n_eval",
        "gap_mae_mev",
        "r0_gap_mae_mev",
        "self_gain_mev",
        "net_gain_vs_r0_mev",
        "tax_recovered_pct",
        "tau_conj_deg",
        "tau_spsp_deg",
        "tau_sp2sp3_deg",
        "tau_ring_deg",
        "tau_all_deg",
        "net_tau_all_gain_deg",
        "dir_conf",
        "dtau_per_round_str",
        "status",
        "notes",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))
