"""Unified DDP-native command-line interface for chemfix.

Subcommands:
  convert               Stream-convert pairs JSONL(.gz) into memory-mapped cache & surgery plans
  prepare-smiles-split  Convert official SMILES-only splits (OGB valid/test-dev) into cache & plans
  validate              Verify converted cache & plan binary integrity and SO(3) depth order
  calibrate     Audit empirical DFT dihedral distributions against calibrated basin centers
  anchor-audit  Analyze anchor atom distance |p_a - p_d| vs dihedral angle tau
  train         Launch single-GPU or multi-GPU/multi-node DDP closed-loop training
  evaluate      Evaluate a saved checkpoint (single/DDP, DFT-Oracle, K-conformer ensemble)
  rmd17         Run conservative Energy + Force geometric-sensitivity benchmark on rMD17
  smoke         Run end-to-end verification checks (single-process or torchrun DDP)
  summarize             Aggregate completed experiment runs into Main & Ablation Tables (MD/CSV/JSON)
  manifest              Print and export the complete Full-Scale Experiment Pipeline Manifest
  upload                Upload dataset folders to ModelScope Hub via MODELSCOPE_API_TOKEN
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any

from .. import __version__
from ..config import (
    ALL_EXTERNAL_BASELINE_TRACKS,
    ALL_TRAINABLE_TRACKS,
    BASELINE_PRESETS,
    DEMOL_PRESETS,
    GOTEN_PRESETS,
    ExperimentConfig,
    apply_overrides,
    build_preset_config,
    normalize_track_name,
    parse_kv_pairs,
)
from ..constants import TARGET_NAMES
from ..data import (
    audit_anchor_distance_vs_tau,
    audit_cache_leakage,
    audit_raw_data_and_cross_leakage,
    backfill_cache_targets,
    calibrate_basins_from_jsonl,
    calibrate_basins_from_plans,
    convert_pairs_to_cache,
    convert_smiles_split_to_cache,
    validate_pairs_cache,
)
from ..reporting import build_experiment_manifest, summarize_experiment_suite


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if reconf is not None:
            try:
                reconf(encoding="utf-8")
            except (ValueError, OSError):
                pass


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="chemfix",
        description="Dual-track closed-loop molecular 3D conformation refinement.",
    )
    ap.add_argument("--version", action="version", version=f"chemfix {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # --- convert ---
    p_conv = sub.add_parser("convert", help="Convert pairs JSONL(.gz) into cache + plans")
    p_conv.add_argument("--pairs", required=True, help="Input pairs JSONL or JSONL.gz")
    p_conv.add_argument("--cache-out", required=True, help="Output cache directory")
    p_conv.add_argument("--plans-out", required=True, help="Output surgery plans directory")
    p_conv.add_argument("--gap-unit", choices=("ha", "ev"), required=True, help="ha (QM9) or ev (PCQ/M3D)")
    p_conv.add_argument("--workers", type=int, default=1, help="Multiprocessing workers")
    p_conv.add_argument("--limit", type=int, default=None, help="Optional record cap")
    p_conv.add_argument("--stats-out", default=None, help="Optional output JSON path for stats")
    p_conv.add_argument("--seed", type=int, default=42, help="Split RNG seed")
    p_conv.add_argument(
        "--split-mode",
        choices=(
            "auto",
            "qm9",
            "qm9_goten",
            "pcq",
            "pcq_official",
            "m3d_random",
            "m3d_scaffold",
            "scaffold",
            "record",
            "file",
        ),
        default="qm9",
        help="Dataset split protocol (qm9_goten | pcq_official | m3d_random | m3d_scaffold | qm9 | pcq | record | file)",
    )
    p_conv.add_argument("--split-file", default=None, help="External split index file (.npy/.npz/.json)")
    p_conv.add_argument(
        "--also-scaffold-split",
        action="store_true",
        help="Also write Bemis-Murcko OOD split_scaffold.npy alongside split.npy",
    )
    p_conv.add_argument(
        "--also-internal-val",
        action="store_true",
        help="Also write internal paired validation split_internal_val.npy alongside full-train split.npy",
    )
    p_conv.add_argument(
        "--save-oracle-pos",
        action="store_true",
        help="Materialize DFT-torsion-aligned pos_dft.npy into cache directory",
    )
    p_conv.add_argument(
        "--rdkit-conformer-mode",
        choices=("recorded", "demol_single", "etkdg_single"),
        default="recorded",
        help=(
            "RDKit conformer source: 'recorded' keeps pos from pairs JSONL; "
            "'demol_single' regenerates DeMol/Uni-Mol single-conformer RDKit (num_confs=1, zero MMFF screening); "
            "'etkdg_single' regenerates single unrelaxed ETKDG conformer (zero MMFF)"
        ),
    )
    p_conv.add_argument("--val-size", type=int, default=None, help="Explicit validation set count override")
    p_conv.add_argument("--test-size", type=int, default=None, help="Explicit test set count override")
    p_conv.add_argument(
        "--allow-no-rdkit",
        action="store_true",
        help="Allow pure-NumPy featurization fallback when RDKit is not installed",
    )

    # --- prepare-smiles-split ---
    p_ssp = sub.add_parser(
        "prepare-smiles-split",
        help="Convert official SMILES-only split (e.g. OGB-LSC PCQM4Mv2 valid/test-dev) to cache + inference plans",
    )
    p_ssp.add_argument("--input", required=True, help="Input OGB data.csv(.gz) or JSONL(.gz)")
    p_ssp.add_argument("--cache-out", required=True, help="Output cache directory")
    p_ssp.add_argument("--plans-out", required=True, help="Output inference surgery plans directory")
    p_ssp.add_argument("--gap-unit", choices=("ev", "ha"), default="ev")
    p_ssp.add_argument("--split-file", default=None, help="Optional split index file (.pt/.npz/.json/.npy)")
    p_ssp.add_argument("--split-key", default="valid", help="Split key in split-file (valid | test-dev | test-challenge)")
    p_ssp.add_argument("--smiles-col", default="smiles")
    p_ssp.add_argument("--gap-col", default="homolumogap")
    p_ssp.add_argument(
        "--num-confs",
        type=int,
        default=1,
        help="Number of RDKit conformers (default: 1 = DeMol/PCQ single-conformer protocol, no MMFF screening)",
    )
    p_ssp.add_argument(
        "--conformer-mode",
        choices=("demol_single", "etkdg_single", "mmff_best_of_k"),
        default="demol_single",
        help="Conformer generation protocol (default: demol_single = single EmbedMolecule + local relax, zero MMFF screening)",
    )
    p_ssp.add_argument("--workers", type=int, default=1)
    p_ssp.add_argument("--limit", type=int, default=None)
    p_ssp.add_argument("--seed", type=int, default=42)

    # --- validate ---
    p_val = sub.add_parser("validate", help="Validate converted cache + plans integrity")
    p_val.add_argument("--cache", required=True, help="Cache directory")
    p_val.add_argument("--plans", required=True, help="Plans directory")
    p_val.add_argument("--sample-size", type=int, default=200)
    p_val.add_argument(
        "--allow-unlabeled",
        action="store_true",
        help="Allow unlabeled official valid/test-dev records (NaN gap / basin==0)",
    )

    # --- calibrate ---
    p_cal = sub.add_parser("calibrate", help="Audit empirical DFT dihedral basin centers")
    grp = p_cal.add_mutually_exclusive_group(required=True)
    grp.add_argument("--plans", help="Converted surgery plans directory")
    grp.add_argument("--pairs", help="Raw pairs JSONL(.gz) file")
    p_cal.add_argument("--limit", type=int, default=None)
    p_cal.add_argument("--out", default=None, help="Output JSON report path")

    # --- anchor-audit ---
    p_anc = sub.add_parser("anchor-audit", help="Audit anchor distance |a - d| vs dihedral tau")
    p_anc.add_argument("--cache", required=True)
    p_anc.add_argument("--plans", required=True)
    p_anc.add_argument("--limit", type=int, default=None)

    # --- audit-leakage ---
    p_lek = sub.add_parser(
        "audit-leakage",
        help="Verify within-dataset & cross-dataset zero leakage and export PCQ decontamination masks",
    )
    p_lek.add_argument("--data-root", default="data", help="Root folder containing *_pairs directories")
    p_lek.add_argument("--cache-root", default=None, help="Optional root folder containing *_pairs_cache")
    p_lek.add_argument("--sample-per-dataset", type=int, default=20000)
    p_lek.add_argument("--skip-cross-mask", action="store_true")
    p_lek.add_argument("--out-json", default="outputs/leakage_audit/leakage_audit.json")
    p_lek.add_argument("--out-md", default="outputs/leakage_audit/leakage_audit.md")

    # --- backfill-targets ---
    p_bft = sub.add_parser(
        "backfill-targets",
        help="Backfill all 12 QM9 or all 4 Molecule3D tasks into an existing cache/targets.npy",
    )
    p_bft.add_argument("--cache", required=True, help="Converted *_pairs_cache directory")
    p_bft.add_argument("--pairs-dir", required=True, help="Raw *_pairs directory containing *_all_targets.npz")

    # --- train ---
    p_tr = sub.add_parser("train", help="Run closed-loop training (single-GPU or torchrun/SLURM DDP)")
    p_tr.add_argument("--track", choices=ALL_TRAINABLE_TRACKS, default=None)
    p_tr.add_argument("--config", default=None, help="Path to JSON config file or run directory")
    p_tr.add_argument(
        "--preset",
        default=None,
        help=(
            f"Named preset (demol: {sorted(DEMOL_PRESETS)}; goten: {sorted(GOTEN_PRESETS)}; "
            f"visnet/tensornet: {sorted(BASELINE_PRESETS)})"
        ),
    )
    p_tr.add_argument("--cache", required=True, help="Converted cache directory")
    p_tr.add_argument("--plans", required=True, help="Converted surgery plans directory")
    p_tr.add_argument("--val-cache", default=None, help="Optional external official validation cache directory")
    p_tr.add_argument("--val-plans", default=None, help="Optional external official validation surgery plans directory")
    p_tr.add_argument("--test-cache", default=None, help="Optional external official test cache directory")
    p_tr.add_argument("--test-plans", default=None, help="Optional external official test surgery plans directory")
    p_tr.add_argument(
        "--target",
        choices=TARGET_NAMES,
        default=None,
        help="Single-target training shortcut (any of the 12 QM9 / OGB targets, e.g. gap, mu, alpha, homo, lumo, u0)",
    )
    p_tr.add_argument("--out-dir", default=None, help="Output run directory")
    p_tr.add_argument("--backbone-ckpt", default=None, help="Optional warm-start backbone checkpoint")
    p_tr.add_argument("--resume", default=None, help="Resume full trainer state from checkpoint")
    p_tr.add_argument("--device", default="cuda", help="Device (cuda | cpu)")
    p_tr.add_argument(
        "--split-variant",
        default=None,
        help="Split variant override (default | random | scaffold)",
    )
    p_tr.add_argument(
        "--input-geom",
        choices=("rdkit", "dft"),
        default=None,
        help="Training 3D geometry protocol: rdkit (default) or dft (train on DFT coordinates)",
    )
    p_tr.add_argument(
        "--eval-input-geom",
        choices=("rdkit", "dft"),
        default=None,
        help="Val/Test 3D geometry protocol: set 'rdkit' with '--input-geom dft' for DFT-train -> RDKit-eval (defaults to --input-geom)",
    )
    p_tr.add_argument(
        "--decontaminated-eval-only",
        action="store_true",
        help="Filter val/test splits by decontaminated_mask.npy (excludes PCQM4Mv2-overlapping SMILES)",
    )
    p_tr.add_argument(
        "--lora-rank",
        type=int,
        default=None,
        help="Optional LoRA adapter rank (>0 freezes base linear layers and enables LoRA fine-tuning)",
    )
    p_tr.add_argument(
        "--suite-role",
        default=None,
        help="Optional explicit reporting role tag (baseline | main | oracle | ablation | scaling)",
    )
    p_tr.add_argument(
        "--suite-dataset",
        default=None,
        help="Optional explicit reporting dataset tag (e.g. pcq | m3d | m3d_scaffold | qm9)",
    )
    p_tr.add_argument(
        "--suite-notes",
        default=None,
        help="Optional explicit reporting description tag",
    )
    p_tr.add_argument(
        "--ddp-find-unused",
        action="store_true",
        help="Enable DDP find_unused_parameters (default False for maximum speed)",
    )
    p_tr.add_argument("--set-train", action="append", default=[], metavar="KEY=VAL")
    p_tr.add_argument("--set-refine", action="append", default=[], metavar="KEY=VAL")
    p_tr.add_argument("--set-loss", action="append", default=[], metavar="KEY=VAL")
    p_tr.add_argument("--set-model", action="append", default=[], metavar="KEY=VAL")
    p_tr.add_argument("--dry-run", action="store_true", help="Build config/model, log summary, and exit")

    # --- evaluate ---
    p_ev = sub.add_parser("evaluate", help="Evaluate a trained checkpoint (single-GPU or sharded DDP)")
    p_ev.add_argument("--checkpoint", required=True, help="Path to best.pt / last.pt / ema_best.pt")
    p_ev.add_argument("--cache", required=True)
    p_ev.add_argument("--plans", required=True)
    p_ev.add_argument("--val-cache", default=None, help="Optional external validation cache override")
    p_ev.add_argument("--val-plans", default=None, help="Optional external validation plans override")
    p_ev.add_argument("--test-cache", default=None, help="Optional external test cache override")
    p_ev.add_argument("--test-plans", default=None, help="Optional external test plans override")
    p_ev.add_argument("--target", choices=TARGET_NAMES, default=None, help="Optional target name override")
    p_ev.add_argument("--split", choices=("train", "val", "test"), default="val")
    p_ev.add_argument("--split-variant", default=None, help="Split variant (default | random | scaffold)")
    p_ev.add_argument("--input-geom", choices=("rdkit", "dft"), default="rdkit")
    p_ev.add_argument(
        "--decontaminated-eval-only",
        action="store_true",
        help="Filter val/test evaluation to molecules with decontaminated_mask.npy == True",
    )
    p_ev.add_argument("--batch-size", type=int, default=32)
    p_ev.add_argument("--num-workers", type=int, default=2)
    p_ev.add_argument("--rounds", type=int, default=None, help="Optional refinement rounds override")
    p_ev.add_argument(
        "--set-refine",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Zero-training RefineConfig override on saved checkpoint (e.g. forward_mode=lock_nearest_basin)",
    )
    p_ev.add_argument(
        "--set-model",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Optional model config override on saved checkpoint",
    )
    p_ev.add_argument(
        "--ensemble-k",
        type=int,
        default=1,
        help="Test-time K-conformer ensemble count (>1 runs equal-compute R=0 conformer ensemble)",
    )
    p_ev.add_argument("--seed", type=int, default=42, help="Conformer ensemble RNG seed")
    p_ev.add_argument("--no-ema", action="store_true", help="Evaluate raw weights instead of EMA")
    p_ev.add_argument("--device", default="cuda")
    p_ev.add_argument("--out", default=None, help="Optional JSON output path")
    p_ev.add_argument(
        "--save-preds-npz",
        default=None,
        help="Optional OGB-LSC compatible .npz output path storing ordered 1D y_pred",
    )
    p_ev.add_argument(
        "--output-unit",
        choices=("ev", "native"),
        default="ev",
        help="Prediction unit for --save-preds-npz (ev for OGB-LSC PCQM4Mv2; native otherwise)",
    )
    p_ev.add_argument(
        "--write-arm-dir",
        default=None,
        help="Optional arm directory to populate config.json + final_metrics.json (val & test) for Main Table",
    )
    p_ev.add_argument("--suite-role", default=None)
    p_ev.add_argument("--suite-dataset", default=None)
    p_ev.add_argument("--suite-notes", default=None)

    # --- rmd17 ---
    p_rmd = sub.add_parser(
        "rmd17",
        help="Run conservative Energy + Force local geometric-sensitivity benchmark on rMD17",
    )
    p_rmd.add_argument(
        "--track",
        choices=("demol", "goten", "chemfix_transformer", "chemfix_gnn"),
        default="goten",
    )
    p_rmd.add_argument("--npz", default=None, help="Path to rmd17_<molecule>.npz")
    p_rmd.add_argument("--synthetic", action="store_true", help="Use synthetic conservative MD trajectory")
    p_rmd.add_argument("--molecule", default="aspirin", help="Molecule name tag")
    p_rmd.add_argument("--split-id", type=int, default=1, help="rMD17 predefined split ID (1..5)")
    p_rmd.add_argument(
        "--splits",
        default=None,
        help="Comma-separated official rMD17 split IDs (e.g. '1,2,3,4,5' for GotenNet 5-split mean±std)",
    )
    p_rmd.add_argument("--preset", default="smoke", help="Model preset")
    p_rmd.add_argument("--steps", type=int, default=1000)
    p_rmd.add_argument("--batch-size", type=int, default=16)
    p_rmd.add_argument("--lr", type=float, default=3e-4)
    p_rmd.add_argument("--no-ic-feats", action="store_true", help="Ablate internal-coordinate injection")
    p_rmd.add_argument("--seed", type=int, default=42)
    p_rmd.add_argument("--device", default="cuda")
    p_rmd.add_argument("--out-dir", required=True, help="Output benchmark directory")

    # --- smoke ---
    p_sm = sub.add_parser("smoke", help="Run end-to-end closed-loop self-test (single-GPU or torchrun DDP)")
    p_sm.add_argument(
        "--track",
        choices=("demol", "goten", "chemfix_transformer", "chemfix_gnn"),
        default="demol",
    )
    p_sm.add_argument("--cache", default=None, help="Optional converted cache (synthetic if omitted)")
    p_sm.add_argument("--plans", default=None, help="Optional converted plans (synthetic if omitted)")
    p_sm.add_argument("--preset", default="smoke", help="Model preset (e.g. smoke or production)")
    p_sm.add_argument("--steps", type=int, default=3)
    p_sm.add_argument("--batch-size", type=int, default=4)
    p_sm.add_argument("--accum-steps", type=int, default=2, help="Gradient accumulation steps to test no_sync")
    p_sm.add_argument("--amp", choices=("none", "bf16"), default="none")
    p_sm.add_argument("--device", default="cuda")
    p_sm.add_argument("--out-dir", default=None)

    # --- summarize ---
    p_sum = sub.add_parser(
        "summarize",
        help="Aggregate completed runs into Main Table & Ablation Table (Markdown/CSV/JSON)",
    )
    p_sum.add_argument("--exp-root", required=True, help="Root directory containing experiment arm folders")
    p_sum.add_argument(
        "--oracle-mae",
        action="append",
        default=[],
        metavar="[TRACK:]DATASET=MEV",
        help="Optional DFT Oracle MAE in meV for Conformational Tax Recovery %% (e.g. pcq=91.4)",
    )
    p_sum.add_argument("--out-md", default=None, help="Output Markdown path (default: <exp-root>/main_table.md)")
    p_sum.add_argument("--out-csv", default=None, help="Output CSV path (default: <exp-root>/main_table.csv)")
    p_sum.add_argument("--out-json", default=None, help="Output JSON path (default: <exp-root>/main_table.json)")

    # --- manifest ---
    p_man = sub.add_parser(
        "manifest",
        help="Generate and inspect the focused Core Experiment Pipeline Manifest (Markdown/JSON)",
    )
    p_man.add_argument(
        "--suite-mode",
        choices=("default", "main_all_tasks", "m3d_rdkit_main", "qm9_native_main", "gap_rdkit_sota"),
        default="default",
        help=(
            "Manifest profile: 'm3d_rdkit_main' (GotenNet-style Molecule3D RDKit benchmark), "
            "'qm9_native_main' (100%% native from-scratch QM9 12-property RDKit benchmark, zero fine-tuning), "
            "'main_all_tasks' (dual-framework main methods + 0-train ablations), or 'default'"
        ),
    )
    p_man.add_argument("--budget-profile", choices=("paper", "stage_a"), default="paper")
    p_man.add_argument("--ablation-budget-profile", choices=("stage_a", "paper"), default="stage_a")
    p_man.add_argument("--seeds", default="42", help="Comma-separated random seeds (e.g. '42' or '42,43,44')")
    p_man.add_argument("--with-oracle", action="store_true", help="Include optional PCQM4Mv2 DFT-Oracle training arm")
    p_man.add_argument("--with-ic-r0-in-main", action="store_true", help="Also run +IC R=0 arm in Table 1")
    p_man.add_argument("--no-vanilla", action="store_true")
    p_man.add_argument("--no-ensemble", action="store_true")
    p_man.add_argument("--no-ablations", action="store_true")
    p_man.add_argument("--no-hyperparam", action="store_true")
    p_man.add_argument("--qm9-all-targets", action="store_true", help="Include all 12 QM9 property targets")
    p_man.add_argument("--exp-root", default=None, help="Optional experiment root to probe live arm completion status")
    p_man.add_argument("--out-md", default=None, help="Optional output Markdown file path")
    p_man.add_argument("--out-json", default=None, help="Optional output JSON file path")

    # --- upload ---
    p_up = sub.add_parser("upload", help="Upload dataset folder to ModelScope Hub")
    p_up.add_argument("--local-dir", required=True)
    p_up.add_argument("--repo-id", required=True, help="ModelScope dataset repo ID (e.g. user/dataset)")
    p_up.add_argument("--path-in-repo", default="")
    p_up.add_argument("--token", default=os.environ.get("MODELSCOPE_API_TOKEN"))
    p_up.add_argument("--commit-message", default=None)

    return ap


def _resolve_experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    track = normalize_track_name(args.track or "demol")
    if args.config is not None:
        exp_cfg = ExperimentConfig.load(args.config)
        if args.track is not None:
            exp_cfg.train.track = normalize_track_name(args.track)
        if args.preset is not None:
            preset_cfg = build_preset_config(track=exp_cfg.train.track, preset=args.preset)
            if exp_cfg.train.track == "demol":
                exp_cfg.demol = preset_cfg.demol
            elif exp_cfg.train.track == "goten":
                exp_cfg.goten = preset_cfg.goten
            else:
                exp_cfg.baseline = preset_cfg.baseline
                exp_cfg.refine = preset_cfg.refine
                exp_cfg.loss = preset_cfg.loss
            exp_cfg.refine.hidden_dim = preset_cfg.refine.hidden_dim
    else:
        preset = args.preset or ("production" if track == "demol" else "base")
        exp_cfg = build_preset_config(track=track, preset=preset)

    exp_cfg.train = apply_overrides(exp_cfg.train, parse_kv_pairs(args.set_train))
    exp_cfg.refine = apply_overrides(exp_cfg.refine, parse_kv_pairs(args.set_refine))
    exp_cfg.loss = apply_overrides(exp_cfg.loss, parse_kv_pairs(args.set_loss))
    if exp_cfg.train.track == "demol":
        exp_cfg.demol = apply_overrides(exp_cfg.demol, parse_kv_pairs(args.set_model))
    elif exp_cfg.train.track == "goten":
        exp_cfg.goten = apply_overrides(exp_cfg.goten, parse_kv_pairs(args.set_model))
        if args.backbone_ckpt:
            exp_cfg.goten.pretrained_ckpt = args.backbone_ckpt
    else:
        exp_cfg.baseline = apply_overrides(exp_cfg.baseline, parse_kv_pairs(args.set_model))

    if args.out_dir is not None:
        exp_cfg.train.out_dir = args.out_dir
    if getattr(args, "split_variant", None) is not None:
        exp_cfg.train.split_variant = args.split_variant
    if getattr(args, "input_geom", None) is not None:
        exp_cfg.train.input_geom = args.input_geom
    if getattr(args, "eval_input_geom", None) is not None:
        exp_cfg.train.eval_input_geom = args.eval_input_geom
    if getattr(args, "decontaminated_eval_only", False):
        exp_cfg.train.decontaminated_eval_only = True
    if getattr(args, "lora_rank", None) is not None:
        exp_cfg.train.lora_rank = int(args.lora_rank)
    if getattr(args, "val_cache", None) is not None:
        exp_cfg.train.val_cache = args.val_cache
    if getattr(args, "val_plans", None) is not None:
        exp_cfg.train.val_plans = args.val_plans
    if getattr(args, "test_cache", None) is not None:
        exp_cfg.train.test_cache = args.test_cache
    if getattr(args, "test_plans", None) is not None:
        exp_cfg.train.test_plans = args.test_plans
    if getattr(args, "target", None) is not None:
        t_idx = TARGET_NAMES.index(args.target)
        exp_cfg.loss.target_indices = (t_idx,)
        exp_cfg.loss.target_weights = (1.0,)
        # Auto-select GotenNet / equivariant baseline physical Dipole / <R^2> readouts on single-task mu / r2
        explicit_model_kv = parse_kv_pairs(getattr(args, "set_model", None))
        explicit_train_kv = parse_kv_pairs(getattr(args, "set_train", None))
        if exp_cfg.train.track == "goten":
            if args.target == "mu" and "readout_mode" not in explicit_model_kv:
                exp_cfg.goten.readout_mode = "dipole"
            elif args.target == "r2" and "readout_mode" not in explicit_model_kv:
                exp_cfg.goten.readout_mode = "electronic_spatial_extent"
            if (
                exp_cfg.goten.readout_mode in ("dipole", "electronic_spatial_extent")
                and "standardize_targets" not in explicit_train_kv
            ):
                exp_cfg.train.standardize_targets = False
        elif exp_cfg.train.track in ALL_EXTERNAL_BASELINE_TRACKS:
            if args.target == "mu" and "readout_mode" not in explicit_model_kv:
                if exp_cfg.train.track in ("painn", "et", "visnet", "schnet", "tensornet"):
                    exp_cfg.baseline.readout_mode = "dipole"
                    if "standardize_targets" not in explicit_train_kv:
                        exp_cfg.train.standardize_targets = False
    return exp_cfg


def _save_config_with_meta(
    exp_cfg: ExperimentConfig,
    path: str,
    *,
    role: str | None = None,
    dataset: str | None = None,
    notes: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    payload = exp_cfg.to_dict()
    meta: dict[str, Any] = dict(extra_meta or {})
    if role:
        meta["role"] = role
    if dataset:
        meta["dataset"] = dataset
    if notes:
        meta["notes"] = notes
    if meta:
        payload["suite_meta"] = meta
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def _cmd_train(args: argparse.Namespace) -> int:
    exp_cfg = _resolve_experiment_config(args)
    try:
        from ..data.dataset import build_pairs_loaders, cycling_loader
        from ..models import (
            DeMolTrack,
            apply_lora,
            build_track_model,
            mark_lora_trainable,
            summarize_parameters,
        )
        from ..training import (
            ClosedLoopTrainer,
            RankZeroLogger,
            TargetStandardizer,
            cleanup_distributed,
            describe_environment,
            dist_barrier,
            init_distributed,
            set_seed,
            write_json,
        )
    except ModuleNotFoundError as exc:
        if args.dry_run and exc.name and exc.name.startswith("torch"):
            os.makedirs(exp_cfg.train.out_dir, exist_ok=True)
            _save_config_with_meta(
                exp_cfg,
                os.path.join(exp_cfg.train.out_dir, "config.json"),
                role=args.suite_role,
                dataset=args.suite_dataset,
                notes=args.suite_notes,
            )
            print(
                f"[dry-run] config verified (no torch in interpreter) -> {exp_cfg.train.out_dir}/config.json",
                flush=True,
            )
            return 0
        raise
    dist_ctx = init_distributed(args.device)
    # Identical base seed across all ranks guarantees identical model initialization
    set_seed(exp_cfg.train.seed)

    if dist_ctx.is_main:
        os.makedirs(exp_cfg.train.out_dir, exist_ok=True)
    dist_barrier(dist_ctx)

    logger = RankZeroLogger(exp_cfg.train.out_dir, enabled=dist_ctx.is_main)
    try:
        env = describe_environment(dist_ctx.device, dist_ctx)
        logger(
            f"[chemfix] track={exp_cfg.train.track} train_input_geom={exp_cfg.train.input_geom} "
            f"eval_input_geom={exp_cfg.train.effective_eval_input_geom} "
            f"split_variant={exp_cfg.train.split_variant} out_dir={exp_cfg.train.out_dir}"
        )
        logger(f"[chemfix] env={env}")

        model = build_track_model(exp_cfg, device="cpu")
        if args.backbone_ckpt and isinstance(model, DeMolTrack):
            missing, _ = model.load_pretrained_backbone(args.backbone_ckpt)
            logger(f"[chemfix] warm-started DeMol backbone ({len(missing)} head/IC keys init fresh)")

        if exp_cfg.train.lora_rank > 0:
            n_replaced = apply_lora(
                model,
                rank=exp_cfg.train.lora_rank,
                alpha=exp_cfg.train.lora_alpha,
                dropout=exp_cfg.train.lora_dropout,
            )
            lora_counts = mark_lora_trainable(
                model,
                train_embeddings=exp_cfg.train.lora_train_embeddings,
            )
            logger(
                f"[chemfix] LoRA enabled (rank={exp_cfg.train.lora_rank}, modules={n_replaced}): "
                f"trainable={lora_counts['total'] / 1e6:.2f}M "
                f"(lora={lora_counts['lora'] / 1e6:.2f}M, heads={lora_counts['heads'] / 1e6:.2f}M)"
            )

        param_summary = summarize_parameters(model)
        logger(
            f"[chemfix] parameters: total={int(param_summary['total']) / 1e6:.2f}M "
            f"trainable={int(param_summary['trainable']) / 1e6:.2f}M"
        )

        if args.dry_run:
            if dist_ctx.is_main:
                _save_config_with_meta(
                    exp_cfg,
                    os.path.join(exp_cfg.train.out_dir, "config.json"),
                    role=args.suite_role,
                    dataset=args.suite_dataset,
                    notes=args.suite_notes,
                )
            dist_barrier(dist_ctx)
            logger("[dry-run] model and config verified; exiting before data loading.")
            return 0

        datasets, loaders = build_pairs_loaders(
            args.cache,
            args.plans,
            exp_cfg.train.batch_size,
            num_workers=exp_cfg.train.num_workers,
            seed=exp_cfg.train.seed,
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
            shard_eval=True,
            split_variant=exp_cfg.train.split_variant,
            input_geom=exp_cfg.train.input_geom,
            eval_input_geom=exp_cfg.train.effective_eval_input_geom,
            train_subset_size=exp_cfg.train.train_subset_size,
            train_subset_seed=exp_cfg.train.train_subset_seed,
            val_cache_dir=exp_cfg.train.val_cache or None,
            val_plan_dir=exp_cfg.train.val_plans or None,
            test_cache_dir=exp_cfg.train.test_cache or None,
            test_plan_dir=exp_cfg.train.test_plans or None,
            decontaminated_eval_only=exp_cfg.train.decontaminated_eval_only,
        )
        logger(
            f"[chemfix] splits ({exp_cfg.train.split_variant}): train={len(datasets['train'])} "
            f"val={len(datasets['val'])} test={len(datasets['test'])}"
        )

        standardizer = (
            TargetStandardizer.fit(datasets["train"].target_matrix())
            if exp_cfg.train.standardize_targets
            else None
        )
        if dist_ctx.is_main:
            _save_config_with_meta(
                exp_cfg,
                os.path.join(exp_cfg.train.out_dir, "config.json"),
                role=args.suite_role,
                dataset=args.suite_dataset,
                notes=args.suite_notes,
            )
            if standardizer is not None:
                standardizer.save(os.path.join(exp_cfg.train.out_dir, "standardizer.json"))
        dist_barrier(dist_ctx)

        trainer = ClosedLoopTrainer(
            model,
            exp_cfg,
            standardizer=standardizer,
            dist_ctx=dist_ctx,
            ddp_find_unused=args.ddp_find_unused,
        )
        if args.resume:
            payload = trainer.load_checkpoint(args.resume)
            logger(f"[chemfix] resumed from {args.resume} at step={payload.get('step')}")

        accum = max(1, exp_cfg.train.accum_steps)
        start_epoch = (trainer.step * accum) // max(1, len(loaders["train"]))
        result = trainer.fit(
            cycling_loader(loaders["train"], start_epoch=start_epoch),
            loaders["val"],
            log_fn=logger,
        )

        # Reload best.pt (validation-selected checkpoint) before final val/test reporting
        dist_barrier(dist_ctx)
        best_ckpt = os.path.join(exp_cfg.train.out_dir, "best.pt")
        eval_ckpt_tag = "last"
        best_eval_step = int(result["steps"])
        if os.path.isfile(best_ckpt):
            loaded_best = trainer.load_checkpoint(best_ckpt, restore_optimizer=False)
            eval_ckpt_tag = "best"
            best_eval_step = int(loaded_best.get("step", best_eval_step))
            logger(
                f"[chemfix] reloaded best.pt (step={best_eval_step}) for final val/test evaluation"
            )

        final_metrics: dict[str, Any] = {}
        for split in ("val", "test"):
            m = trainer.evaluate(loaders[split])
            final_metrics[split] = m
            mae_str = " ".join(f"{k}_mae={v:.4g}" for k, v in m["mae"].items())
            logger(f"[{split} ({eval_ckpt_tag}@{best_eval_step})] n={m['n']} loss={m['loss']:.5g} {mae_str}")

        if dist_ctx.is_main:
            write_json(
                os.path.join(exp_cfg.train.out_dir, "final_metrics.json"),
                {
                    "steps": result["steps"],
                    "best_step": best_eval_step,
                    "evaluated_checkpoint": eval_ckpt_tag,
                    "input_geom": exp_cfg.train.effective_eval_input_geom,
                    "train_input_geom": exp_cfg.train.input_geom,
                    "eval_input_geom": exp_cfg.train.effective_eval_input_geom,
                    "train_elapsed_s": result.get("elapsed_s"),
                    "train_steps_per_sec": result.get("steps_per_sec"),
                    "n_train": len(datasets["train"]),
                    "param_total": int(param_summary["total"]),
                    "param_trainable": int(param_summary["trainable"]),
                    "splits": final_metrics,
                    "history": result["history"][-20:],
                },
            )
        dist_barrier(dist_ctx)
        return 0
    finally:
        cleanup_distributed(dist_ctx)
        logger.close()


def _cmd_evaluate(args: argparse.Namespace) -> int:
    import torch

    from ..data.dataset import build_pairs_loaders
    from ..models import apply_lora, build_track_model
    from ..training import (
        ClosedLoopTrainer,
        TargetStandardizer,
        cleanup_distributed,
        dist_barrier,
        init_distributed,
        write_json,
    )

    dist_ctx = init_distributed(args.device)
    try:
        payload = torch.load(args.checkpoint, map_location="cpu")
        if "config" not in payload:
            raise ValueError(f"Checkpoint {args.checkpoint!r} does not contain embedded 'config'.")
        exp_cfg = ExperimentConfig.from_dict(payload["config"])
        ckpt_had_refine = bool(exp_cfg.refine.enabled and exp_cfg.refine.n_rounds > 0)
        refine_kv = parse_kv_pairs(getattr(args, "set_refine", None))
        model_kv = parse_kv_pairs(getattr(args, "set_model", None))
        requested_refine = apply_overrides(exp_cfg.refine, refine_kv) if refine_kv else exp_cfg.refine

        rounds_override = args.rounds
        if ckpt_had_refine and (not requested_refine.enabled or requested_refine.n_rounds == 0):
            # Keep refine_head instantiated for strict state_dict loading while forcing 0 rounds at eval
            build_refine = apply_overrides(
                requested_refine,
                {"enabled": "true", "n_rounds": str(payload["config"]["refine"]["n_rounds"])},
            )
            exp_cfg.refine = build_refine
            if rounds_override is None:
                rounds_override = 0
        else:
            exp_cfg.refine = requested_refine

        if model_kv:
            if exp_cfg.train.track == "demol":
                exp_cfg.demol = apply_overrides(exp_cfg.demol, model_kv)
            elif exp_cfg.train.track == "goten":
                exp_cfg.goten = apply_overrides(exp_cfg.goten, model_kv)
            else:
                exp_cfg.baseline = apply_overrides(exp_cfg.baseline, model_kv)

        if args.target is not None:
            t_idx = TARGET_NAMES.index(args.target)
            exp_cfg.loss.target_indices = (t_idx,)
            exp_cfg.loss.target_weights = (1.0,)

        model = build_track_model(exp_cfg, device="cpu")
        if exp_cfg.train.lora_rank > 0:
            apply_lora(
                model,
                rank=exp_cfg.train.lora_rank,
                alpha=exp_cfg.train.lora_alpha,
                dropout=exp_cfg.train.lora_dropout,
            )
        std = (
            TargetStandardizer.from_state_dict(payload["standardizer"])
            if payload.get("standardizer") is not None
            else None
        )
        trainer = ClosedLoopTrainer(model, exp_cfg, standardizer=std, dist_ctx=dist_ctx)
        trainer.load_checkpoint(args.checkpoint, restore_optimizer=False)

        split_variant = args.split_variant or exp_cfg.train.split_variant
        decontam_eval = bool(
            getattr(args, "decontaminated_eval_only", False) or exp_cfg.train.decontaminated_eval_only
        )
        _, loaders = build_pairs_loaders(
            args.cache,
            args.plans,
            args.batch_size,
            num_workers=args.num_workers,
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
            shard_eval=True,
            split_variant=split_variant,
            input_geom=args.input_geom,
            val_cache_dir=args.val_cache,
            val_plan_dir=args.val_plans,
            test_cache_dir=args.test_cache,
            test_plan_dir=args.test_plans,
            decontaminated_eval_only=decontam_eval,
        )

        def _run_eval_on(split_name: str) -> dict[str, Any]:
            if args.ensemble_k > 1:
                return trainer.evaluate_conformer_ensemble(
                    loaders[split_name],
                    ensemble_k=args.ensemble_k,
                    seed=args.seed,
                    use_ema=not args.no_ema,
                )
            return trainer.evaluate(
                loaders[split_name],
                use_ema=not args.no_ema,
                n_rounds_override=rounds_override,
            )

        if args.write_arm_dir:
            splits_out = {sp: _run_eval_on(sp) for sp in ("val", "test")}
            metrics = splits_out[args.split]
            if dist_ctx.is_main:
                arm_cfg = ExperimentConfig.from_dict(exp_cfg.to_dict())
                arm_cfg.refine = requested_refine
                arm_cfg.train.eval_input_geom = args.input_geom
                arm_cfg.train.split_variant = split_variant
                arm_cfg.train.decontaminated_eval_only = decontam_eval
                if rounds_override is not None:
                    arm_cfg.refine.n_rounds = int(rounds_override)
                elif args.ensemble_k > 1:
                    arm_cfg.refine.n_rounds = 0
                extra_meta: dict[str, Any] = {}
                if args.ensemble_k > 1:
                    extra_meta["ensemble_k"] = int(args.ensemble_k)
                if decontam_eval:
                    extra_meta["decontaminated_only"] = True
                if refine_kv:
                    extra_meta["zero_train_refine_overrides"] = dict(refine_kv)
                _save_config_with_meta(
                    arm_cfg,
                    os.path.join(args.write_arm_dir, "config.json"),
                    role=args.suite_role,
                    dataset=args.suite_dataset,
                    notes=args.suite_notes,
                    extra_meta=extra_meta,
                )
                write_json(
                    os.path.join(args.write_arm_dir, "final_metrics.json"),
                    {
                        "steps": int(payload.get("step", 0)),
                        "best_step": int(payload.get("best_step", payload.get("step", 0))),
                        "evaluated_checkpoint": os.path.basename(args.checkpoint),
                        "ensemble_k": int(args.ensemble_k),
                        "input_geom": args.input_geom,
                        "train_input_geom": exp_cfg.train.input_geom,
                        "eval_input_geom": args.input_geom,
                        "splits": splits_out,
                    },
                )
        else:
            metrics = _run_eval_on(args.split)

        if args.save_preds_npz:
            import numpy as np

            pred_target = args.target or TARGET_NAMES[exp_cfg.loss.target_indices[0]]
            _, y_pred = trainer.predict_ordered(
                loaders[args.split],
                target_name=pred_target,
                use_ema=not args.no_ema,
                n_rounds_override=rounds_override,
                output_unit=args.output_unit,
            )
            if dist_ctx.is_main:
                os.makedirs(os.path.dirname(os.path.abspath(args.save_preds_npz)) or ".", exist_ok=True)
                np.savez_compressed(args.save_preds_npz, y_pred=y_pred)
                print(
                    f"[{args.split}] exported ordered y_pred (n={len(y_pred)}, unit={args.output_unit}) "
                    f"-> {args.save_preds_npz}",
                    flush=True,
                )

        if dist_ctx.is_main:
            print(
                f"[{args.split}] world_size={dist_ctx.world_size} "
                f"n={metrics['n']} loss={metrics['loss']:.5g} mae={metrics['mae']}",
                flush=True,
            )
            if metrics.get("r0_mae") is not None:
                print(f"[{args.split}] r0_mae={metrics['r0_mae']}", flush=True)
            if metrics.get("tau_err_deg_by_type"):
                print(f"[{args.split}] tau_err_deg={metrics['tau_err_deg_by_type']}", flush=True)
            if metrics.get("basin_acc") is not None:
                print(f"[{args.split}] basin_acc={metrics['basin_acc']:.4f}", flush=True)
            if args.out:
                write_json(args.out, metrics)
        dist_barrier(dist_ctx)
        return 0
    finally:
        cleanup_distributed(dist_ctx)


def _cmd_rmd17(args: argparse.Namespace) -> int:
    import torch

    from ..data.rmd17 import load_rmd17_npz, write_synthetic_rmd17_npz
    from ..models import vendor_goten_available
    from ..training.dist import set_seed
    from ..training.rmd17 import run_rmd17_benchmark, run_rmd17_multi_split_benchmark

    norm_track = normalize_track_name(args.track)
    if norm_track == "goten" and not vendor_goten_available():
        print("[SKIP] Track B dependencies (torch_geometric / e3nn) not installed.", flush=True)
        return 0

    tmp_ctx = None
    try:
        npz_path = args.npz
        if args.synthetic or not npz_path:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="chemfix_rmd17_")
            npz_path = os.path.join(tmp_ctx.name, f"rmd17_{args.molecule}.npz")
            write_synthetic_rmd17_npz(npz_path, n_frames=80, seed=args.seed)

        bundle = load_rmd17_npz(
            npz_path,
            molecule=args.molecule,
            split_id=args.split_id,
            seed=args.seed,
        )
        set_seed(args.seed)
        dev = args.device
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"

        exp_cfg = build_preset_config(track=args.track, preset=args.preset)
        exp_cfg.train.total_steps = args.steps
        exp_cfg.train.warmup_steps = max(1, args.steps // 10)
        exp_cfg.train.batch_size = args.batch_size
        exp_cfg.train.lr = args.lr
        exp_cfg.train.seed = args.seed
        exp_cfg.train.out_dir = args.out_dir
        exp_cfg.train.log_every = max(1, args.steps // 5)
        exp_cfg.train.eval_every = max(1, args.steps // 2)
        if args.no_ic_feats:
            exp_cfg.demol.bond_ic_feats = False
            exp_cfg.goten.use_atom_ic_feats = False

        if args.splits:
            split_ids = tuple(int(s.strip()) for s in args.splits.split(",") if s.strip())
            run_rmd17_multi_split_benchmark(
                npz_path,
                exp_cfg,
                molecule=args.molecule,
                split_ids=split_ids,
                device=dev,
                log_fn=lambda m: print(m, flush=True),
            )
        else:
            run_rmd17_benchmark(bundle, exp_cfg, device=dev, log_fn=lambda m: print(m, flush=True))
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _write_synthetic_smoke_cache(cache_dir: str, plans_dir: str, n_mols: int = 16) -> None:
    """Create a multi-scaffold synthetic cache + plans covering all 4 soft plane types + 0-plane."""
    import numpy as np

    from ..chem.dihedral import compute_dihedral_deg

    records = []
    for idx in range(n_mols):
        angle = 0.3 + 0.15 * idx
        kind = idx % 6
        if kind == 4:
            # 5-membered puckered ring (type 4: ring5, distinct ring5 scaffold)
            pos5 = [
                [0.00, 0.00, 0.00],
                [1.52, 0.00, 0.22 + 0.03 * (idx % 3)],
                [2.00, 1.42, -0.10],
                [0.76, 2.30, 0.00],
                [-0.48, 1.42, -0.15],
            ]
            tau_tr = compute_dihedral_deg((3, 2, 0, 1), np.asarray(pos5))
            rec = {
                "key": idx,
                "z": [6, 6, 6, 6, 6],
                "pos": pos5,
                "bonds": [[0, 1, 1, 1], [1, 2, 1, 1], [2, 3, 1, 1], [3, 4, 1, 1], [4, 0, 1, 1]],
                "gap": 5.0 + 0.1 * idx,
                "planes": [
                    {
                        "type": 4,
                        "u": 0,
                        "v": 2,
                        "side": [1],
                        "depth": 1,
                        "order": 0,
                        "ring_size": 5,
                        "tau_r": -tau_tr,
                        "tau_d": -25.0,
                    }
                ],
            }
        elif kind == 5:
            # Rigid 6-membered aromatic benzene ring (0 rotatable planes, distinct ring6 scaffold)
            pos6 = [
                [1.40 * float(np.cos(k * np.pi / 3.0)), 1.40 * float(np.sin(k * np.pi / 3.0)), 0.0]
                for k in range(6)
            ]
            rec = {
                "key": idx,
                "z": [6, 6, 6, 6, 6, 6],
                "pos": pos6,
                "bonds": [[k, (k + 1) % 6, 4, 1] for k in range(6)],
                "gap": 5.0 + 0.1 * idx,
                "planes": [],
            }
        else:
            # Acyclic 4-carbon chain covering plane types 1 (conj), 2 (spsp), and 3 (sp2sp3)
            ptype = (kind % 3) + 1
            target_deg = {1: -180.0, 2: -66.0, 3: -73.0}[ptype]
            b0_order = 2 if ptype in (1, 3) else 1
            b2_order = 2 if ptype == 1 else 1
            pos4 = [
                [0.0, 1.4, 0.0],
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [
                    1.5 + 0.5 * float(np.cos(angle)),
                    1.3 * float(np.cos(angle)),
                    1.3 * float(np.sin(angle)),
                ],
            ]
            tau_trainer = compute_dihedral_deg((0, 1, 2, 3), np.asarray(pos4))
            rec = {
                "key": idx,
                "z": [6, 6, 6, 6],
                "pos": pos4,
                "bonds": [[0, 1, b0_order, 0], [1, 2, 1, 0], [2, 3, b2_order, 0]],
                "gap": 5.0 + 0.1 * idx,
                "planes": [
                    {
                        "type": ptype,
                        "u": 1,
                        "v": 2,
                        "side": [3],
                        "depth": 1,
                        "order": 0,
                        "ring_size": 0,
                        "tau_r": -tau_trainer,
                        "tau_d": target_deg,
                    }
                ],
            }
        records.append(json.dumps(rec))

    jsonl_path = os.path.join(cache_dir, "_synthetic_pairs.jsonl")
    os.makedirs(cache_dir, exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(records) + "\n")
    convert_pairs_to_cache(
        jsonl_path,
        cache_dir,
        plans_dir,
        gap_unit="ev",
        split_mode="m3d_random" if n_mols >= 18 else "qm9",
        also_scaffold_split=True,
        allow_no_rdkit=True,
        verbose=False,
    )


def _cmd_smoke(args: argparse.Namespace) -> int:
    import torch

    from ..data.dataset import build_pairs_loaders, cycling_loader
    from ..models import build_track_model, vendor_goten_available
    from ..training import (
        ClosedLoopTrainer,
        TargetStandardizer,
        broadcast_object,
        cleanup_distributed,
        dist_barrier,
        init_distributed,
        set_seed,
    )

    norm_track = normalize_track_name(args.track)
    if norm_track == "goten" and not vendor_goten_available():
        if int(os.environ.get("RANK", "0")) == 0:
            print("[SKIP] Track B dependencies (torch_geometric / e3nn) not installed.", flush=True)
        return 0

    dist_ctx = init_distributed(args.device)
    tmp_ctx = None
    cache_dir, plans_dir, out_dir = args.cache, args.plans, args.out_dir

    try:
        # Rank 0 creates temporary synthetic workspace and broadcasts paths to all ranks
        if not cache_dir or not plans_dir or not out_dir:
            if dist_ctx.is_main:
                tmp_ctx = tempfile.TemporaryDirectory(prefix="chemfix_smoke_")
                if not cache_dir or not plans_dir:
                    cache_dir = os.path.join(tmp_ctx.name, "cache")
                    plans_dir = os.path.join(tmp_ctx.name, "plans")
                    _write_synthetic_smoke_cache(cache_dir, plans_dir, n_mols=16)
                if not out_dir:
                    out_dir = os.path.join(tmp_ctx.name, "run")
            cache_dir, plans_dir, out_dir = broadcast_object(
                (cache_dir, plans_dir, out_dir), dist_ctx, src=0
            )
        dist_barrier(dist_ctx)
        assert cache_dir is not None and plans_dir is not None and out_dir is not None

        fails: list[str] = []

        def _check(name: str, ok: bool, detail: str = "") -> None:
            if dist_ctx.is_main:
                status = "PASS" if ok else "FAIL"
                print(f"[{status}] {name} {detail}".rstrip(), flush=True)
            if not ok:
                fails.append(name)

        set_seed(42)
        device = dist_ctx.device

        exp_cfg = build_preset_config(track=args.track, preset=args.preset)
        exp_cfg.train.total_steps = args.steps
        exp_cfg.train.warmup_steps = 1
        exp_cfg.train.batch_size = args.batch_size
        exp_cfg.train.accum_steps = args.accum_steps
        exp_cfg.train.amp = args.amp
        exp_cfg.train.num_workers = 0
        exp_cfg.train.log_every = 1
        exp_cfg.train.eval_every = max(1, args.steps)
        exp_cfg.train.save_every = max(1, args.steps)
        exp_cfg.train.out_dir = out_dir

        datasets, loaders = build_pairs_loaders(
            cache_dir,
            plans_dir,
            batch_size=args.batch_size,
            num_workers=0,
            seed=exp_cfg.train.seed,
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
            shard_eval=True,
        )
        batch0 = next(iter(loaders["train"]))
        batch0_dev = {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch0.items()
            if k != "plan"
        }
        plan0_dev = {k: v.to(device) for k, v in batch0["plan"].items()}

        # 1. Zero-init identity check
        model0 = build_track_model(exp_cfg).to(device)
        out0 = model0(batch0_dev, plan0_dev)
        dtau_max = max((float(d.detach().abs().max()) for d in out0.dtau_rounds), default=0.0)
        drift = float((out0.pos_final - batch0_dev["pos"].float()).abs().max())
        _check("zero-init dtau == 0", dtau_max < 1e-6, f"max={dtau_max:.2e}")
        _check("zero-init coordinate identity", drift < 1e-5, f"drift={drift:.2e}")
        _check("finite property readout", bool(torch.isfinite(out0.prop).all()))

        # 2. Closed-loop property -> refinement head gradient check
        out0.prop.square().mean().backward()
        head_grads = [
            p.grad for n, p in model0.named_parameters() if "refine_head" in n and p.grad is not None
        ]
        _check(
            "property gradient flows through surgery into refine_head",
            any(bool(g.abs().sum() > 0) for g in head_grads),
        )
        del model0, out0

        # 3. DDP ClosedLoopTrainer fit (tests DDP reducer + no_sync gradient accumulation)
        set_seed(42)
        std = TargetStandardizer.fit(datasets["train"].target_matrix())
        trainer = ClosedLoopTrainer(
            build_track_model(exp_cfg),
            exp_cfg,
            standardizer=std,
            dist_ctx=dist_ctx,
        )
        res = trainer.fit(cycling_loader(loaders["train"]), loaders["val"])
        _check("fit completed target steps", res["steps"] == args.steps)

        # 4. Verify DDP parameter bit-synchronization across ranks after optimizer updates
        if dist_ctx.ddp:
            import torch.distributed as dist

            sample_param = next(p for p in trainer.raw_model.parameters() if p.requires_grad)
            local_copy = sample_param.detach().float().clone()
            rank0_copy = local_copy.clone()
            dist.broadcast(rank0_copy, src=0)
            max_diff = float((rank0_copy - local_copy).abs().max())
            _check(
                f"DDP parameters bit-identical across {dist_ctx.world_size} ranks",
                bool(torch.equal(rank0_copy, local_copy)),
                f"max_diff={max_diff:.2e}",
            )

        # 5. Sharded distributed evaluation check
        metrics = trainer.evaluate(loaders["val"])
        _check("sharded evaluate aggregated full val count", metrics["n"] == len(datasets["val"]), f"n={metrics['n']}")
        _check("evaluate returns MAE", "gap" in metrics["mae"])
        _check("evaluate returns r0_mae in pairs mode", metrics["r0_mae"] is not None)

        # 6. Checkpoint round-trip + barrier-synchronized DDP resume
        ckpt_path = os.path.join(out_dir, "last.pt")
        dist_barrier(dist_ctx)
        _check("checkpoint saved", os.path.exists(ckpt_path))
        set_seed(42)
        exp_cfg2 = ExperimentConfig.from_dict(exp_cfg.to_dict())
        exp_cfg2.train.total_steps = args.steps + 1
        trainer2 = ClosedLoopTrainer(
            build_track_model(exp_cfg2),
            exp_cfg2,
            dist_ctx=dist_ctx,
        )
        loaded = trainer2.load_checkpoint(ckpt_path)
        _check("checkpoint step restored", int(loaded["step"]) == args.steps)
        res2 = trainer2.fit(cycling_loader(loaders["train"], start_epoch=1), None)
        _check("checkpoint resumed +1 step", res2["steps"] == args.steps + 1)

        dist_barrier(dist_ctx)
        if fails:
            if dist_ctx.is_main:
                print(f"[smoke] FAILED ({len(fails)} checks): {fails}", flush=True)
            return 1
        if dist_ctx.is_main:
            print(f"[smoke] ALL GREEN (world_size={dist_ctx.world_size})", flush=True)
        return 0
    finally:
        dist_barrier(dist_ctx)
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        cleanup_distributed(dist_ctx)


def _cmd_upload(args: argparse.Namespace) -> int:
    if not args.token:
        raise SystemExit("Missing ModelScope API token: set MODELSCOPE_API_TOKEN or pass --token.")
    if not os.path.isdir(args.local_dir):
        raise SystemExit(f"Directory does not exist: {args.local_dir}")
    from modelscope.hub.api import HubApi

    api = HubApi()
    api.login(args.token)
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=args.local_dir,
        repo_type="dataset",
        path_in_repo=args.path_in_repo,
        commit_message=(
            args.commit_message
            or f"upload {args.path_in_repo or os.path.basename(args.local_dir)}"
        ),
    )
    print("UPLOAD_OK", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "convert":
        convert_pairs_to_cache(
            args.pairs,
            args.cache_out,
            args.plans_out,
            args.gap_unit,
            workers=args.workers,
            limit=args.limit,
            stats_out=args.stats_out,
            seed=args.seed,
            split_mode=args.split_mode,
            split_file=args.split_file,
            also_scaffold_split=args.also_scaffold_split,
            also_internal_val=args.also_internal_val,
            save_oracle_pos=args.save_oracle_pos,
            rdkit_conformer_mode=args.rdkit_conformer_mode,
            val_size=args.val_size,
            test_size=args.test_size,
            allow_no_rdkit=args.allow_no_rdkit,
        )
        return 0

    if args.command == "prepare-smiles-split":
        convert_smiles_split_to_cache(
            args.input,
            args.cache_out,
            args.plans_out,
            gap_unit=args.gap_unit,
            split_file=args.split_file,
            split_key=args.split_key,
            smiles_col=args.smiles_col,
            gap_col=args.gap_col,
            num_confs=args.num_confs,
            conformer_mode=args.conformer_mode,
            workers=args.workers,
            limit=args.limit,
            seed=args.seed,
        )
        return 0

    if args.command == "validate":
        report = validate_pairs_cache(
            args.cache,
            args.plans,
            sample_size=args.sample_size,
            allow_unlabeled=args.allow_unlabeled,
        )
        return 0 if report.ok else 1

    if args.command == "calibrate":
        if args.plans:
            calibrate_basins_from_plans(args.plans, out_path=args.out)
        else:
            calibrate_basins_from_jsonl(args.pairs, limit=args.limit, out_path=args.out)
        return 0

    if args.command == "anchor-audit":
        audit_anchor_distance_vs_tau(args.cache, args.plans, limit=args.limit)
        return 0

    if args.command == "audit-leakage":
        report = audit_raw_data_and_cross_leakage(
            args.data_root,
            limit_per_dataset=args.sample_per_dataset if args.sample_per_dataset > 0 else None,
            write_decontaminated_masks=not args.skip_cross_mask,
        )
        cache_reports: dict[str, Any] = {}
        if args.cache_root and os.path.isdir(args.cache_root):
            for entry in sorted(os.listdir(args.cache_root)):
                cdir = os.path.join(args.cache_root, entry)
                if os.path.isdir(cdir) and os.path.isfile(os.path.join(cdir, "index.npy")):
                    cache_reports[entry] = audit_cache_leakage(cdir).to_dict()
        report["converted_caches"] = cache_reports
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        all_ok = bool(report.get("ok", True)) and all(
            c.get("ok", True) for c in cache_reports.values()
        )
        print(
            f"[audit-leakage] ok={all_ok} -> {args.out_json}",
            flush=True,
        )
        return 0 if all_ok else 1

    if args.command == "backfill-targets":
        info = backfill_cache_targets(args.cache, args.pairs_dir)
        print(f"[backfill-targets] {info}", flush=True)
        return 0

    if args.command == "train":
        return _cmd_train(args)

    if args.command == "evaluate":
        return _cmd_evaluate(args)

    if args.command == "rmd17":
        return _cmd_rmd17(args)

    if args.command == "smoke":
        return _cmd_smoke(args)

    if args.command == "summarize":
        raw_oracles = parse_kv_pairs(args.oracle_mae)
        oracle_map = {k: float(v) for k, v in raw_oracles.items()}
        res = summarize_experiment_suite(
            args.exp_root,
            oracle_mae_overrides=oracle_map,
            out_md=args.out_md,
            out_csv=args.out_csv,
            out_json=args.out_json,
        )
        print(res["markdown"], flush=True)
        print(
            f"[summarize] wrote {res['n_completed_arms']} arms -> "
            f"MD: {res['markdown_path']} | CSV: {res['csv_path']}",
            flush=True,
        )
        return 0

    if args.command == "manifest":
        seed_tuple = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()) or (42,)
        res = build_experiment_manifest(
            suite_mode=args.suite_mode,
            budget_profile=args.budget_profile,
            ablation_budget_profile=args.ablation_budget_profile,
            include_oracle=args.with_oracle,
            include_vanilla=not args.no_vanilla,
            include_ic_r0_in_main=args.with_ic_r0_in_main,
            include_ensemble=not args.no_ensemble,
            include_ablations=not args.no_ablations,
            include_hyperparam=not args.no_hyperparam,
            qm9_all_targets=args.qm9_all_targets,
            seeds=seed_tuple,
            exp_root=args.exp_root,
            out_md=args.out_md,
            out_json=args.out_json,
        )
        print(res["markdown"], flush=True)
        return 0

    if args.command == "upload":
        return _cmd_upload(args)

    parser.error(f"Unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
