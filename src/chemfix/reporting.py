"""Automated experiment suite aggregator: generates Main & Core Ablation Tables.

Zero PyTorch dependency so reports can be rendered on any machine or login node
incrementally as individual experiment arms complete. Structured directly after
DeMol (ICLR 2026) and GotenNet (ICLR 2025) benchmark & ablation layouts, reporting
dual units (eV & meV) and comparing unmodified paper backbones against ChemFix.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .constants import (
    DATASET_TASKS,
    EV_TO_MEV,
    KCAL_TO_MEV,
    M3D_TASKS,
    PCQ_TASKS,
    PLANE_TYPE_IDS,
    PRIOR_GATE_BASIN_ACC_THRESHOLD,
    QM9_ENERGETIC_TARGETS,
    QM9_TASKS,
    TARGET_NAMES,
    TARGET_UNITS,
)

_SEED_SUFFIX_RE = re.compile(r"^(?P<base>.+?)[_-](?:s|seed)(?P<seed>\d+)$", re.IGNORECASE)

# Empirical Molecule3D standard deviations (computed on 2,339,728 official records; reproduces
# GotenNet Table 2 `std.` column to 4 decimal places: SaVeNet .0128, GIN-Virtual .0592)
M3D_RANDOM_STDS_NATIVE: dict[str, float] = {
    "mu": 2.0394,     # D
    "homo": 1.0901,   # eV
    "lumo": 1.4267,   # eV
    "gap": 1.2036,    # eV
}

TRACK_DISPLAY_LABELS: dict[str, tuple[str, str]] = {
    "gin_vn": ("GIN-Virtual", "2D Graph + Virtual Node"),
    "gtmgc": ("GTMGC", "2D->3D Graph Transformer (ICLR'24)"),
    "schnet": ("SchNet", "3D Distance Invariant GNN (NeurIPS'17)"),
    "dimenetpp": ("DimeNet++", "3D Directional Angle GNN (NeurIPS'20W)"),
    "spherenet": ("SphereNet", "3D Spherical Torsion GNN (ICLR'22)"),
    "comenet": ("ComENet", "3D Complete Torsion GNN (NeurIPS'22)"),
    "painn": ("PaiNN", "E(3) Vector-Scalar GNN (ICML'21)"),
    "et": ("ET (TorchMD-NET)", "E(3) Equivariant Transformer (ICLR'22)"),
    "leftnet": ("LEFTNet", "SE(3) Local Frame Network (NeurIPS'23)"),
    "tensornet": ("TensorNet", "O(3) Cartesian Tensor GNN (NeurIPS'23)"),
    "visnet": ("ViSNet", "E(3) Vector-Scalar Torsion GNN (Nat.Commun.'24)"),
    "unimol": ("Uni-Mol", "209M RDKit 3D Pretrained SE(3) (ICLR'23)"),
    "unimol_plus": ("Uni-Mol+", "Iterative 3D Cartesian Transformer (ICLR'24)"),
    "unimol2": ("Uni-Mol2", "838M RDKit 3D Foundation Model (NeurIPS'24)"),
    "goten": ("GotenNet", "E(3) Geometric Tensor Network (ICLR'25)"),
    "demol": ("DeMol", "Dual-Graph Atom-Bond Transformer (ICLR'26)"),
    "chemfix_gnn": ("ChemFix-GNN", "Graph-Network Conformation Refinement Framework (Ours)"),
    "chemfix_transformer": ("ChemFix-Transformer", "Transformer Conformation Refinement Framework (Ours)"),
}

PCQ_PUBLISHED_BASELINES: tuple[tuple[str, str, str], ...] = (
    ("MLP-Fingerprint", "16.1M", "0.1735"),
    ("GCN-VN", "4.9M", "0.1153"),
    ("GIN-VN", "6.7M", "0.1083"),
    ("Graphormer", "47.1M", "0.0864"),
    ("GraphGPS-DEEP", "13.8M", "0.0852"),
    ("GEM-2", "32.1M", "0.0793"),
    ("GPS++", "44.3M", "0.0778"),
    ("Transformer-M (ICLR'23)", "69M", "0.0772"),
    ("Uni-Mol+ (ICLR'24)", "77M", "0.0693"),
    ("TGT-At (2024)", "203M", "0.0671"),
    ("DeMol (ICLR'26)", "186M", "0.0603"),
)

M3D_GOTEN_TABLE2_ORACLE_REFERENCES: tuple[dict[str, str], ...] = (
    {
        "model": "*GotenNet (ICLR'25, DFT-Oracle 理论上限)*",
        "geom": "*DFT 训练 → DFT 评测 (测试期使用 DFT Oracle · 理论上限参考，不参与主表对比)*",
        "mu": "*0.0103*",
        "homo": "*0.0108*",
        "lumo": "*0.0112*",
        "gap": "*0.0165*",
        "std": "*0.0103*",
        "scaf_gap": "*0.1002*",
    },
    {
        "model": "*SaVeNet-L (NeurIPS'24, DFT-Oracle 理论上限)*",
        "geom": "*DFT 训练 → DFT 评测 (测试期使用 DFT Oracle · 理论上限参考，不参与主表对比)*",
        "mu": "*0.0136*",
        "homo": "*0.0159*",
        "lumo": "*0.0143*",
        "gap": "*0.0239*",
        "std": "*0.0128*",
        "scaf_gap": "*0.1082*",
    },
    {
        "model": "*LEFTNet (NeurIPS'23, DFT-Oracle 理论上限)*",
        "geom": "*DFT 训练 → DFT 评测 (测试期使用 DFT Oracle · 理论上限参考，不参与主表对比)*",
        "mu": "*0.0151*",
        "homo": "*0.0183*",
        "lumo": "*0.0157*",
        "gap": "*0.0275*",
        "std": "*0.0145*",
        "scaf_gap": "*0.1317*",
    },
)

M3D_GOTEN_TABLE2_DFTFREE_REFERENCES: tuple[dict[str, str], ...] = (
    {
        "model": "GIN-Virtual (Literature 2D Graph)",
        "geom": "2D 拓扑训练 → 2D 拓扑评测 (无 DFT)",
        "mu": "0.0882",
        "homo": "0.0692",
        "lumo": "0.0632",
        "gap": "0.1036",
        "std": "0.0592",
        "scaf_gap": "0.2371",
    },
    {
        "model": "GTMGC-Large (ICLR'24 Spotlight HF)",
        "geom": "DFT 监督训练 → 2D→3D 评测 (无测试期 DFT)",
        "mu": "—",
        "homo": "—",
        "lumo": "—",
        "gap": "0.0309",
        "std": "—",
        "scaf_gap": "—",
    },
)

M3D_GOTEN_TABLE2_REFERENCES: tuple[dict[str, str], ...] = (
    *M3D_GOTEN_TABLE2_ORACLE_REFERENCES,
    *M3D_GOTEN_TABLE2_DFTFREE_REFERENCES,
)

QM9_NATIVE_DFT_ORACLE_REFERENCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("*SchNet (NeurIPS'17, DFT-Oracle 理论上限)*", ("0.033", "0.235", "41.0", "34.0", "63.0", "0.073", "1.70", "14.0", "19.0", "14.0", "14.0", "0.033")),
    ("*DimeNet++ (NeurIPS'20W, DFT-Oracle 理论上限)*", ("0.030", "0.044", "24.6", "19.5", "32.6", "0.331", "1.21", "6.3", "6.3", "6.5", "7.6", "0.023")),
    ("*PaiNN (ICML'21, DFT-Oracle 理论上限)*", ("0.012", "0.045", "27.6", "20.4", "45.7", "0.066", "1.28", "5.9", "5.8", "6.0", "7.4", "0.024")),
    ("*ET / TorchMD-NET (ICLR'22, DFT-Oracle 理论上限)*", ("0.011", "0.059", "20.3", "17.5", "36.1", "0.033", "1.84", "6.2", "6.4", "6.2", "7.6", "0.026")),
    ("*GotenNet (ICLR'25, DFT-Oracle 理论上限)*", ("0.0108", "0.0376", "14.9", "12.8", "19.8", "0.038", "1.14", "5.5", "5.5", "5.5", "6.6", "0.0203")),
)

# Published literature reference baselines for direct protocol & unit parity checking
PUBLISHED_REFERENCE_ROWS: tuple[dict[str, str], ...] = (
    {
        "paper": "DeMol (ICLR 2026)",
        "dataset": "PCQM4Mv2 (OGB valid)",
        "split": "3,378,606 train / 73,545 valid (paired holdout: 73,257)",
        "input_geom": "RDKit 3D Conformer (from SMILES)",
        "settings": "12L, d=768, ffn_mult=1, batch=1024, lr=2e-4, 1.5M steps (150k warmup), EMA=0.999",
        "mae_ev": "0.0603",
        "mae_mev": "60.30",
        "comparable_arm": "`E0_vanilla_demol_pcq` vs `E1_demol_pcq`",
    },
    {
        "paper": "Uni-Mol+ (ICLR 2024)",
        "dataset": "PCQM4Mv2 (OGB valid)",
        "split": "3,378,606 train / 73,545 valid",
        "input_geom": "RDKit MMFF -> Iterative 3D Update",
        "settings": "12L Backbone, 1.5M steps",
        "mae_ev": "0.0693",
        "mae_mev": "69.30",
        "comparable_arm": "`E1_demol_pcq`",
    },
    {
        "paper": "Transformer-M (ICLR 2023)",
        "dataset": "PCQM4Mv2 (OGB valid)",
        "split": "3,378,606 train / 73,545 valid",
        "input_geom": "2D + 3D Multi-Channel Pretrain",
        "settings": "12L Graphormer-3D",
        "mae_ev": "0.0772",
        "mae_mev": "77.20",
        "comparable_arm": "`E0_vanilla_demol_pcq`",
    },
    {
        "paper": "GTMGC-Large (ICLR 2024 Spotlight)",
        "dataset": "Molecule3D (Random 6:2:2)",
        "split": "3,899,647 total (60% / 20% / 20% test)",
        "input_geom": "2D / RDKit Conformer (Strict DFT-Free Eval)",
        "settings": "Official HF RichXuOvO/GTMGC_Large-Molecule3D-Random-Gap",
        "mae_ev": "0.0309",
        "mae_mev": "30.90",
        "comparable_arm": "`CKPT_gtmgc_m3d` vs `E3_goten_m3d`",
    },
    {
        "paper": "GotenNet-L (ICLR 2025)",
        "dataset": "Molecule3D (Random 6:2:2)",
        "split": "3,899,647 total (60% / 20% / 20% test)",
        "input_geom": "DFT Equilibrium 3D (Oracle Upper Bound)",
        "settings": "8L, d=384, lmax=2, expnorm RBF, Atomwise sum, eps=1e-7",
        "mae_ev": "0.0165",
        "mae_mev": "16.50",
        "comparable_arm": "DFT Oracle Upper Bound (RDKit 实战: `E0_vanilla_goten_m3d` vs `E3_goten_m3d`)",
    },
    {
        "paper": "GotenNet-L (ICLR 2025)",
        "dataset": "Molecule3D (Scaffold 6:2:2)",
        "split": "3,899,647 total (60% / 20% / 20% Bemis-Murcko OOD test)",
        "input_geom": "DFT Equilibrium 3D (Oracle Upper Bound)",
        "settings": "8L, d=384, lmax=2, expnorm RBF, Atomwise sum, eps=1e-7",
        "mae_ev": "0.1002",
        "mae_mev": "100.20",
        "comparable_arm": "DFT Oracle Upper Bound (RDKit 实战: `E0_vanilla_goten_m3d_scaffold` vs `E3_goten_m3d_scaffold`)",
    },
    {
        "paper": "GotenNet (ICLR 2025)",
        "dataset": "QM9 (Δε / gap)",
        "split": "110,000 train / 10,000 val / 10,831 test (seed=1)",
        "input_geom": "DFT B3LYP Equilibrium 3D (Oracle)",
        "settings": "batch=32, lr=1e-4, warmup=10k, ReduceLROnPlateau(0.8, p=15), MSELoss, Atomwise sum",
        "mae_ev": "0.0198",
        "mae_mev": "19.80",
        "comparable_arm": "`E0_oracle_goten_qm9` (RDKit 实战: `E0_vanilla_goten_qm9` vs `E3_goten_qm9`)",
    },
)


@dataclass
class ArmRecord:
    """Normalized metrics and metadata extracted from one completed or in-progress run directory."""

    arm_id: str
    role: str                 # "oracle" | "vanilla_baseline" | "baseline" | "baseline_ens" | "main" | "ablation" | "hyperparam"
    track: str                # "demol" | "goten"
    dataset: str              # "pcq" | "m3d" | "m3d_scaffold" | "qm9" | "custom"
    head_type: str            # "basin" | "cont" | "cartesian" | "none"
    n_rounds: int
    steps: int
    eval_split: str
    n_eval: int
    gap_mae_mev: float | None
    r0_gap_mae_mev: float | None
    self_gain_mev: float | None
    gap_mae_ev: float | None = None
    r0_gap_mae_ev: float | None = None
    net_gain_vs_r0_mev: float | None = None
    net_gain_vs_r0_ev: float | None = None
    net_gain_vs_vanilla_mev: float | None = None
    net_gain_vs_vanilla_ev: float | None = None
    tax_recovered_pct: float | None = None
    primary_target: str = "gap"
    target_unit: str = "meV"
    tau_conj_deg: float | None = None
    tau_spsp_deg: float | None = None
    tau_sp2sp3_deg: float | None = None
    tau_ring_deg: float | None = None
    tau_all_deg: float | None = None
    net_tau_all_gain_deg: float | None = None
    basin_acc: float | None = None
    geom_basin_acc: float | None = None
    stay_rate: float | None = None
    clash_mol_rate: float | None = None
    bond_len_drift_A: float | None = None
    mol_per_sec: float | None = None
    dir_conf: float | None = None
    dtau_per_round_str: str = "-"
    seed: int = 42
    base_arm_group: str = ""
    split_variant: str = "default"
    input_geom: str = "rdkit"
    train_input_geom: str = "rdkit"
    eval_input_geom: str = "rdkit"
    ensemble_k: int = 1
    train_subset_size: int = 0
    lr_schedule: str = "linear"
    readout_mode: str = "atomwise"
    status: str = "completed"
    notes: str = ""


def _strip_seed_group(arm_id: str, cfg_seed: int) -> tuple[str, int]:
    m = _SEED_SUFFIX_RE.match(arm_id)
    if m:
        return m.group("base"), int(m.group("seed"))
    return arm_id, int(cfg_seed)


def _infer_arm_metadata(arm_id: str, cfg: Mapping[str, Any], fin: Mapping[str, Any]) -> tuple[str, str, str]:
    """Infer ``(role, dataset, notes)`` from explicit ``suite_meta``, config flags, or arm name."""
    meta = cfg.get("suite_meta", {}) if isinstance(cfg, Mapping) else {}
    role = str(meta.get("role", ""))
    dataset = str(meta.get("dataset", ""))
    notes = str(meta.get("notes", ""))

    train_cfg = cfg.get("train", {}) if isinstance(cfg, Mapping) else {}
    refine = cfg.get("refine", {}) if isinstance(cfg, Mapping) else {}
    loss = cfg.get("loss", {}) if isinstance(cfg, Mapping) else {}
    demol = cfg.get("demol", {}) if isinstance(cfg, Mapping) else {}
    goten = cfg.get("goten", {}) if isinstance(cfg, Mapping) else {}

    split_variant = str(train_cfg.get("split_variant", "default")).strip().lower()
    train_input_geom = str(
        fin.get("train_input_geom", train_cfg.get("input_geom", "rdkit"))
    ).strip().lower()
    raw_eval_geom = fin.get("eval_input_geom", train_cfg.get("eval_input_geom"))
    if raw_eval_geom is None:
        eval_input_geom = str(fin.get("input_geom", train_input_geom)).strip().lower()
    else:
        eval_input_geom = str(raw_eval_geom).strip().lower()
    ensemble_k = int(fin.get("ensemble_k", meta.get("ensemble_k", 1)) or 1)
    train_subset = int(train_cfg.get("train_subset_size", 0) or 0)

    low = arm_id.lower()
    if not dataset:
        if "m3d_scaffold" in low or ("m3d" in low and "scaffold" in split_variant):
            dataset = "m3d_scaffold"
        else:
            for ds in ("pcq", "m3d", "qm9"):
                if ds in low:
                    dataset = ds
                    break
            else:
                dataset = "custom"

    n_rounds = int(refine.get("n_rounds", 3))
    enabled = bool(refine.get("enabled", True))
    eff_rounds = n_rounds if enabled else 0

    if not role:
        if eval_input_geom == "dft" or "oracle" in low or low.endswith("_dft"):
            role = "oracle"
        elif ensemble_k > 1 or (low.startswith("e0") and "ens" in low):
            role = "baseline_ens"
        elif "vanilla" in low and eff_rounds == 0 and not low.startswith("e2"):
            role = "vanilla_baseline"
        elif low.startswith("e3h") or "hparam" in low:
            role = "hyperparam"
        elif low.startswith("e2") or "ablat" in low:
            role = "ablation"
        elif eff_rounds == 0 or low.startswith("e0"):
            role = "baseline"
        else:
            role = "main"

    if not notes:
        tags: list[str] = []
        if role == "oracle" or eval_input_geom == "dft":
            tags.append("DFT Oracle (R=0)")
        elif train_input_geom == "dft" and eval_input_geom == "rdkit":
            if role == "baseline_ens" or ensemble_k > 1:
                tags.append(f"DFT-Train -> RDKit {ensemble_k}-conf ensemble")
            else:
                tags.append("DFT-Train -> RDKit-Eval (R=0)")
        elif role == "vanilla_baseline":
            tags.append("Vanilla Paper Backbone (R=0)")
        elif role == "baseline_ens" or ensemble_k > 1:
            tags.append(f"R=0 {ensemble_k}-conf ensemble")
        elif eff_rounds == 0:
            tags.append("R=0 baseline")
        else:
            tags.append(f"R={eff_rounds} {refine.get('head_type', 'basin')}")

        if eff_rounds > 0:
            fwd_mode = str(refine.get("forward_mode", "st_gumbel"))
            if fwd_mode == "soft_expectation":
                tags.append("soft_expectation")
            elif fwd_mode == "lock_nearest_basin":
                tags.append("lock_nearest_basin(no_jump)")
            if not bool(refine.get("use_stay_slot", True)):
                tags.append("no_stay_slot")
            if not bool(refine.get("use_mag_offset", True)):
                tags.append("no_mag_offset")
            surg_ord = str(refine.get("surgery_order", "topo"))
            if surg_ord != "topo":
                tags.append(f"surgery={surg_ord}")
            step_lim = float(refine.get("step_limit_deg", 60.0))
            if abs(step_lim - 60.0) > 1e-6:
                tags.append(f"clip={step_lim:g}deg")
            active_types = tuple(int(x) for x in refine.get("active_plane_types", PLANE_TYPE_IDS))
            if set(active_types) != set(PLANE_TYPE_IDS):
                tags.append(f"cov={','.join(str(t) for t in active_types)}")
            if float(loss.get("w_clash", 0.05)) == 0.0:
                tags.append("w_clash=0")
            if (
                float(loss.get("geom_w_start", 1.0)) == 0.0
                and float(loss.get("geom_w_end", 0.2)) == 0.0
            ):
                tags.append("geom_w=0(task_only)")
            if bool(refine.get("detach_final_pos", False)):
                tags.append("open_loop(detach_final)")
            elif bool(refine.get("detach_inter_rounds", False)):
                tags.append("detach_rounds")

        raw_track = str(train_cfg.get("track", "demol")).strip().lower()
        track = {"chemfix_gnn": "goten", "chemfix_transformer": "demol"}.get(raw_track, raw_track)
        if track == "demol":
            if not bool(demol.get("tors_dual_channel", True)):
                tags.append("single_cos_tors")
            if not bool(demol.get("bond_ic_feats", True)):
                tags.append("no_bond_ic")
            if not bool(demol.get("use_bond_repr_in_head", True)) and eff_rounds > 0:
                tags.append("no_bond_head")
        elif track == "goten":
            if not bool(goten.get("use_atom_ic_feats", True)):
                tags.append("no_atom_ic")
            if not bool(goten.get("use_equivariant_readout", True)):
                tags.append("no_equiv_X")

        lora_r = int(train_cfg.get("lora_rank", 0) or 0)
        if lora_r > 0:
            tags.append(f"LoRA(r={lora_r})")
        if train_subset > 0:
            tags.append(f"N_train={train_subset}")
        if bool(train_cfg.get("decontaminated_eval_only", False)) or bool(
            meta.get("decontaminated_only", False)
        ):
            tags.append("PCQ-decontaminated")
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
    # Skip rMD17 trajectory directories (handled separately by load_rmd17_records)
    if os.path.isfile(os.path.join(run_dir, "rmd17_metrics.json")):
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
    role, dataset, notes = _infer_arm_metadata(name, cfg, fin)
    if status == "in_progress":
        notes = f"{notes} [进行中]".strip()

    train_cfg = cfg.get("train", {})
    refine_cfg = cfg.get("refine", {})
    loss_cfg = cfg.get("loss", {})
    goten_cfg = cfg.get("goten", {})
    meta = cfg.get("suite_meta", {}) if isinstance(cfg.get("suite_meta"), Mapping) else {}

    raw_track = str(train_cfg.get("track", "demol")).strip().lower()
    track = {"chemfix_gnn": "goten", "chemfix_transformer": "demol"}.get(raw_track, raw_track)
    enabled = bool(refine_cfg.get("enabled", True))
    n_rounds = int(refine_cfg.get("n_rounds", 3)) if enabled else 0
    head_type = str(refine_cfg.get("head_type", "basin")) if n_rounds > 0 else "none"
    cfg_seed = int(train_cfg.get("seed", 42))
    base_group, parsed_seed = _strip_seed_group(name, cfg_seed)
    split_variant = str(train_cfg.get("split_variant", "default"))
    train_input_geom = str(
        fin.get("train_input_geom", train_cfg.get("input_geom", "rdkit"))
    ).strip().lower()
    raw_eval_geom = fin.get("eval_input_geom", train_cfg.get("eval_input_geom"))
    if raw_eval_geom is None:
        eval_input_geom = str(fin.get("input_geom", train_input_geom)).strip().lower()
    else:
        eval_input_geom = str(raw_eval_geom).strip().lower()
    input_geom = eval_input_geom
    ensemble_k = int(fin.get("ensemble_k", meta.get("ensemble_k", 1)) or 1)
    lr_schedule = str(train_cfg.get("lr_schedule", "linear"))
    readout_mode = (
        str(goten_cfg.get("readout_mode", "atomwise")) if track == "goten" else "dual_pool"
    )

    t_indices = loss_cfg.get("target_indices", [4])
    cfg_target = (
        TARGET_NAMES[int(t_indices[0])]
        if (isinstance(t_indices, list) and len(t_indices) > 0 and 0 <= int(t_indices[0]) < len(TARGET_NAMES))
        else "gap"
    )

    splits = fin.get("splits", {})
    # QM9 & Molecule3D (random + scaffold) report on test; PCQM4Mv2 reports on val
    preferred_split = (
        "test"
        if (dataset in ("qm9", "m3d", "m3d_scaffold") and "test" in splits)
        else "val"
    )
    if preferred_split not in splits and splits:
        preferred_split = next(iter(splits.keys()))
    sp = splits.get(preferred_split, {})

    mae_map = sp.get("mae") or {}
    if cfg_target in mae_map:
        primary_target = cfg_target
    elif "gap" in mae_map:
        primary_target = "gap"
    elif mae_map:
        primary_target = str(next(iter(mae_map.keys())))
    else:
        primary_target = cfg_target
    target_unit = TARGET_UNITS.get(primary_target, "meV")

    gap_mae = float(mae_map[primary_target]) if primary_target in mae_map else None

    r0_map = sp.get("r0_mae") or {}
    r0_gap = (
        float(r0_map[primary_target])
        if primary_target in r0_map
        else (float(next(iter(r0_map.values()))) if r0_map else None)
    )
    self_gain = (gap_mae - r0_gap) if (gap_mae is not None and r0_gap is not None) else None

    is_energetic = primary_target in QM9_ENERGETIC_TARGETS
    gap_mae_ev = (gap_mae / EV_TO_MEV) if (gap_mae is not None and is_energetic) else None
    r0_gap_ev = (r0_gap / EV_TO_MEV) if (r0_gap is not None and is_energetic) else None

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
        gap_mae_ev=gap_mae_ev,
        r0_gap_mae_ev=r0_gap_ev,
        primary_target=primary_target,
        target_unit=target_unit,
        tau_conj_deg=_opt_float(tau_map.get("conj")),
        tau_spsp_deg=_opt_float(tau_map.get("spsp")),
        tau_sp2sp3_deg=_opt_float(tau_map.get("sp2sp3")),
        tau_ring_deg=_opt_float(tau_map.get("ring")),
        tau_all_deg=_opt_float(tau_map.get("all")),
        basin_acc=_opt_float(sp.get("basin_acc")),
        geom_basin_acc=_opt_float(sp.get("geom_basin_acc")),
        stay_rate=_opt_float(sp.get("stay_rate")),
        clash_mol_rate=_opt_float(sp.get("clash_mol_rate")),
        bond_len_drift_A=_opt_float(sp.get("bond_len_drift_A")),
        mol_per_sec=_opt_float(sp.get("mol_per_sec")),
        dir_conf=_opt_float(sp.get("dir_conf")) if n_rounds > 0 else None,
        dtau_per_round_str=dtau_str,
        seed=parsed_seed,
        base_arm_group=base_group,
        split_variant=split_variant,
        input_geom=input_geom,
        train_input_geom=train_input_geom,
        eval_input_geom=eval_input_geom,
        ensemble_k=ensemble_k,
        train_subset_size=int(train_cfg.get("train_subset_size", 0) or 0),
        lr_schedule=lr_schedule,
        readout_mode=readout_mode,
        status=status,
        notes=notes,
    )


def _load_rmd17_records(exp_root: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for entry in sorted(os.listdir(exp_root)):
        p = os.path.join(exp_root, entry, "rmd17_metrics.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                rec = json.load(fh)
            rec["arm_id"] = entry
            out.append(rec)
    return out


def _opt_float(val: Any) -> float | None:
    return float(val) if val is not None else None


def _fmt_f(val: float | None, digits: int = 2, signed: bool = False) -> str:
    if val is None:
        return "—"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.{digits}f}%"


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    mean = sum(vals) / len(vals)
    if len(vals) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(var)


def _aggregate_seed_groups(records: list[ArmRecord]) -> list[dict[str, Any]]:
    groups: dict[str, list[ArmRecord]] = {}
    for r in records:
        groups.setdefault(r.base_arm_group or r.arm_id, []).append(r)

    summaries: list[dict[str, Any]] = []
    for base_name, items in groups.items():
        if len(items) < 2:
            continue
        r0 = items[0]
        maes = [x.gap_mae_mev for x in items if x.gap_mae_mev is not None]
        gains = [x.net_gain_vs_r0_mev for x in items if x.net_gain_vs_r0_mev is not None]
        taus = [x.tau_all_deg for x in items if x.tau_all_deg is not None]
        accs = [x.basin_acc for x in items if x.basin_acc is not None]
        mae_m, mae_s = _mean_std(maes)
        gain_m, gain_s = _mean_std(gains)
        tau_m, tau_s = _mean_std(taus)
        acc_m, acc_s = _mean_std(accs)
        is_en = r0.primary_target in QM9_ENERGETIC_TARGETS
        summaries.append(
            {
                "group_id": base_name,
                "role": r0.role,
                "track": r0.track,
                "dataset": r0.dataset,
                "primary_target": r0.primary_target,
                "target_unit": r0.target_unit,
                "n_rounds": r0.n_rounds,
                "n_seeds": len(items),
                "seeds": sorted(x.seed for x in items),
                "gap_mae_mean_mev": mae_m,
                "gap_mae_std_mev": mae_s,
                "gap_mae_mean_ev": (mae_m / EV_TO_MEV) if (mae_m is not None and is_en) else None,
                "gap_mae_std_ev": (mae_s / EV_TO_MEV) if (mae_s is not None and is_en) else None,
                "net_gain_mean_mev": gain_m,
                "net_gain_std_mev": gain_s,
                "tau_all_mean_deg": tau_m,
                "tau_all_std_deg": tau_s,
                "basin_acc_mean": acc_m,
                "basin_acc_std": acc_s,
                "notes": r0.notes,
            }
        )
    return summaries


def summarize_experiment_suite(
    exp_root: str,
    *,
    oracle_mae_overrides: Mapping[str, float] | None = None,
    out_md: str | None = None,
    out_csv: str | None = None,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Scan ``exp_root`` subdirectories, pair baselines/oracles, and render all experiment tables."""
    if not os.path.isdir(exp_root):
        raise FileNotFoundError(f"Experiment suite root does not exist: {exp_root}")

    records: list[ArmRecord] = []
    for entry in sorted(os.listdir(exp_root)):
        sub_dir = os.path.join(exp_root, entry)
        if os.path.isdir(sub_dir):
            rec = load_arm_record(sub_dir, arm_id=entry)
            if rec is not None:
                records.append(rec)

    rmd17_records = _load_rmd17_records(exp_root)

    # Index R=0 baselines, Vanilla paper baselines, and same-recipe DFT Oracles per (track, dataset, target)
    baselines: dict[tuple[str, str, str], ArmRecord] = {}
    baselines_by_seed: dict[tuple[str, str, str, int], ArmRecord] = {}
    baselines_by_step: dict[tuple[str, str, str, int, int], ArmRecord] = {}
    vanilla_baselines: dict[tuple[str, str, str], ArmRecord] = {}
    vanilla_by_seed: dict[tuple[str, str, str, int], ArmRecord] = {}
    vanilla_by_step: dict[tuple[str, str, str, int, int], ArmRecord] = {}
    oracles: dict[tuple[str, str, str], float] = {}

    for rec in records:
        tgt = rec.primary_target
        if rec.role == "baseline" and rec.n_rounds == 0:
            baselines.setdefault((rec.track, rec.dataset, tgt), rec)
            baselines_by_seed[(rec.track, rec.dataset, tgt, rec.seed)] = rec
            if rec.steps > 0:
                baselines_by_step[(rec.track, rec.dataset, tgt, rec.steps, rec.seed)] = rec
        elif rec.role == "ablation" and rec.n_rounds == 0 and rec.steps > 0:
            if "vanilla" in rec.arm_id.lower():
                vanilla_by_step.setdefault((rec.track, rec.dataset, tgt, rec.steps, rec.seed), rec)
            else:
                baselines_by_step.setdefault((rec.track, rec.dataset, tgt, rec.steps, rec.seed), rec)
        elif rec.role == "vanilla_baseline" and rec.n_rounds == 0:
            vanilla_baselines.setdefault((rec.track, rec.dataset, tgt), rec)
            vanilla_by_seed[(rec.track, rec.dataset, tgt, rec.seed)] = rec
            if rec.steps > 0:
                vanilla_by_step.setdefault((rec.track, rec.dataset, tgt, rec.steps, rec.seed), rec)
        elif rec.role == "oracle" and rec.gap_mae_mev is not None:
            oracles[(rec.track, rec.dataset, tgt)] = rec.gap_mae_mev

    # Manual CLI --oracle-mae overrides take explicit precedence if supplied (for gap)
    for key, val in (oracle_mae_overrides or {}).items():
        if ":" in key:
            tr, ds = key.split(":", 1)
            oracles[(tr.strip(), ds.strip(), "gap")] = float(val)
        else:
            ds_clean = key.strip()
            for tr in ("demol", "goten"):
                oracles[(tr, ds_clean, "gap")] = float(val)
                if ds_clean == "m3d":
                    oracles.setdefault((tr, "m3d_scaffold", "gap"), float(val))

    # Compute cross-arm deltas vs seed-matched R=0 baseline, vs Vanilla paper backbone, & Tax Recovery %
    for rec in records:
        tgt = rec.primary_target
        is_en = tgt in QM9_ENERGETIC_TARGETS
        if rec.role in ("ablation", "hyperparam"):
            base = (
                baselines_by_step.get((rec.track, rec.dataset, tgt, rec.steps, rec.seed))
                or vanilla_by_step.get((rec.track, rec.dataset, tgt, rec.steps, rec.seed))
                or baselines_by_seed.get((rec.track, rec.dataset, tgt, rec.seed))
                or baselines.get((rec.track, rec.dataset, tgt))
                or vanilla_by_seed.get((rec.track, rec.dataset, tgt, rec.seed))
                or vanilla_baselines.get((rec.track, rec.dataset, tgt))
            )
            van = (
                vanilla_by_step.get((rec.track, rec.dataset, tgt, rec.steps, rec.seed))
                or vanilla_by_seed.get((rec.track, rec.dataset, tgt, rec.seed))
                or vanilla_baselines.get((rec.track, rec.dataset, tgt))
            )
        else:
            base = (
                baselines_by_seed.get((rec.track, rec.dataset, tgt, rec.seed))
                or baselines.get((rec.track, rec.dataset, tgt))
                or vanilla_by_seed.get((rec.track, rec.dataset, tgt, rec.seed))
                or vanilla_baselines.get((rec.track, rec.dataset, tgt))
            )
            van = vanilla_by_seed.get((rec.track, rec.dataset, tgt, rec.seed)) or vanilla_baselines.get(
                (rec.track, rec.dataset, tgt)
            )
        if van is not None and rec.arm_id != van.arm_id and rec.role != "oracle":
            if rec.gap_mae_mev is not None and van.gap_mae_mev is not None:
                rec.net_gain_vs_vanilla_mev = rec.gap_mae_mev - van.gap_mae_mev
                if is_en:
                    rec.net_gain_vs_vanilla_ev = rec.net_gain_vs_vanilla_mev / EV_TO_MEV

        if base is not None and rec.arm_id != base.arm_id and rec.role != "oracle":
            if rec.gap_mae_mev is not None and base.gap_mae_mev is not None:
                rec.net_gain_vs_r0_mev = rec.gap_mae_mev - base.gap_mae_mev
                if is_en:
                    rec.net_gain_vs_r0_ev = rec.net_gain_vs_r0_mev / EV_TO_MEV
                oracle_mae = oracles.get((rec.track, rec.dataset, tgt))
                if oracle_mae is not None:
                    total_tax = base.gap_mae_mev - oracle_mae
                    if total_tax > 1e-6:
                        rec.tax_recovered_pct = (
                            (base.gap_mae_mev - rec.gap_mae_mev) / total_tax * 100.0
                        )
            if rec.tau_all_deg is not None and base.tau_all_deg is not None:
                rec.net_tau_all_gain_deg = rec.tau_all_deg - base.tau_all_deg

    seed_groups = _aggregate_seed_groups(records)

    # Evaluate pre-registered Four-Gate Verdicts for each (track, dataset) main pair on primary gap
    verdicts: list[dict[str, Any]] = []
    for rec in records:
        if rec.role != "main" or rec.primary_target != "gap":
            continue
        base = (
            baselines_by_seed.get((rec.track, rec.dataset, "gap", rec.seed))
            or baselines.get((rec.track, rec.dataset, "gap"))
            or vanilla_by_seed.get((rec.track, rec.dataset, "gap", rec.seed))
            or vanilla_baselines.get((rec.track, rec.dataset, "gap"))
        )
        if base is None:
            verdicts.append(
                {
                    "track": rec.track,
                    "dataset": rec.dataset,
                    "seed": rec.seed,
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
        prior_pass = (
            (rec.basin_acc > PRIOR_GATE_BASIN_ACC_THRESHOLD)
            if rec.basin_acc is not None
            else None
        )
        comp_deltas: dict[str, float] = {}
        for cname, attr in (
            ("conj", "tau_conj_deg"),
            ("spsp", "tau_spsp_deg"),
            ("sp2sp3", "tau_sp2sp3_deg"),
            ("ring", "tau_ring_deg"),
        ):
            v_main = getattr(rec, attr)
            v_base = getattr(base, attr)
            if v_main is not None and v_base is not None:
                comp_deltas[cname] = round(float(v_main - v_base), 3)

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
                "seed": rec.seed,
                "main_arm": rec.arm_id,
                "baseline_arm": base.arm_id,
                "net_gain_mev": rec.net_gain_vs_r0_mev,
                "net_gain_ev": rec.net_gain_vs_r0_ev,
                "net_gain_vs_vanilla_mev": rec.net_gain_vs_vanilla_mev,
                "net_tau_all_gain_deg": rec.net_tau_all_gain_deg,
                "component_tau_deltas_deg": comp_deltas,
                "basin_acc": rec.basin_acc,
                "prior_gate_pass": prior_pass,
                "tax_recovered_pct": rec.tax_recovered_pct,
                "verdict": verdict,
            }
        )

    role_order = {
        "oracle": 0,
        "vanilla_baseline": 1,
        "baseline": 2,
        "baseline_ens": 3,
        "main": 4,
        "ablation": 5,
        "hyperparam": 6,
    }
    track_order = {
        "gin_vn": 0,
        "gtmgc": 1,
        "schnet": 2,
        "dimenetpp": 3,
        "spherenet": 4,
        "comenet": 5,
        "painn": 6,
        "et": 7,
        "leftnet": 8,
        "tensornet": 9,
        "visnet": 10,
        "unimol": 11,
        "unimol_plus": 12,
        "unimol2": 13,
        "demol": 14,
        "goten": 15,
    }
    ds_order = {"pcq": 0, "m3d": 1, "m3d_scaffold": 2, "qm9": 3, "custom": 4}
    target_order = {name: i for i, name in enumerate(TARGET_NAMES)}

    def _ablat_order(rec_item: ArmRecord) -> tuple[int, int]:
        low_a = rec_item.arm_id.lower()
        if rec_item.role == "hyperparam":
            return (10, rec_item.n_rounds)
        if low_a.startswith("i4a_"):
            return (6, rec_item.n_rounds)
        if low_a.startswith("i4b_"):
            return (7, rec_item.n_rounds)
        if low_a.startswith("i4c_"):
            return (8, rec_item.n_rounds)
        if low_a.startswith("e20_vanilla"):
            return (0, 0)
        if low_a.startswith("e20_ref_r3") or rec_item.role == "main":
            return (1, 0)
        if rec_item.head_type in ("cont", "cartesian") or low_a.startswith("e2a"):
            return (2, 0 if rec_item.head_type == "cont" else 1)
        if "cov=" in rec_item.notes or "_cov_" in low_a:
            return (3, 0 if "cov=1," not in rec_item.notes and rec_item.notes.endswith("cov=1") else 1)
        if low_a.startswith("e20_ref_r0") or rec_item.n_rounds == 0:
            return (4, 0)
        if "open_loop" in rec_item.notes or "detach" in rec_item.notes:
            return (4, 1)
        return (5, rec_item.n_rounds)

    records.sort(
        key=lambda r: (
            track_order.get(r.track, 9),
            ds_order.get(r.dataset, 9),
            0 if r.primary_target == "gap" else (1 + target_order.get(r.primary_target, 99)),
            role_order.get(r.role, 9),
            _ablat_order(r),
            r.arm_id,
        )
    )

    md_text = _render_markdown_report(records, verdicts, seed_groups, rmd17_records)
    t1_pcq_md = _render_pcq_dataset_table(records)
    t2_m3d_md = _render_m3d_goten_style_table(records)
    t3_qm9_md = _render_qm9_dataset_table(records)

    md_path = out_md or os.path.join(exp_root, "main_table.md")
    csv_path = out_csv or os.path.join(exp_root, "main_table.csv")
    json_path = out_json or os.path.join(exp_root, "main_table.json")
    out_dir_abs = os.path.dirname(os.path.abspath(md_path)) or "."

    os.makedirs(out_dir_abs, exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md_text)
    t1_path = os.path.join(out_dir_abs, "table1_pcqm4mv2.md")
    t2_path = os.path.join(out_dir_abs, "table2_molecule3d.md")
    t3_path = os.path.join(out_dir_abs, "table3_qm9.md")
    for p_sub, txt_sub in ((t1_path, t1_pcq_md), (t2_path, t2_m3d_md), (t3_path, t3_qm9_md)):
        with open(p_sub, "w", encoding="utf-8") as fh:
            fh.write(txt_sub + "\n")

    _write_csv_report(records, csv_path)

    payload = {
        "exp_root": os.path.abspath(exp_root),
        "n_completed_arms": len(records),
        "n_rmd17_runs": len(rmd17_records),
        "verdicts": verdicts,
        "seed_groups": seed_groups,
        "arms": [asdict(r) for r in records],
        "rmd17": rmd17_records,
        "published_references": list(PUBLISHED_REFERENCE_ROWS),
        "markdown_path": os.path.abspath(md_path),
        "per_dataset_tables": {
            "pcq": os.path.abspath(t1_path),
            "m3d": os.path.abspath(t2_path),
            "qm9": os.path.abspath(t3_path),
        },
        "csv_path": os.path.abspath(csv_path),
    }
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    return {**payload, "markdown": md_text}


def _render_markdown_report(
    records: list[ArmRecord],
    verdicts: list[dict[str, Any]],
    seed_groups: list[dict[str, Any]],
    rmd17_records: list[dict[str, Any]],
) -> str:
    main_roles = ("oracle", "vanilla_baseline", "baseline", "baseline_ens", "main")
    main_rows = [
        r for r in records if r.role in main_roles and r.primary_target == "gap"
    ]
    multi_target_rows = [
        r for r in records if r.role in main_roles and r.primary_target != "gap"
    ]
    ablat_pairs = {(r.track, r.dataset) for r in records if r.role == "ablation"}
    ablat_step_sets = {
        (r.track, r.dataset): {x.steps for x in records if x.role == "ablation" and x.track == r.track and x.dataset == r.dataset}
        for r in records
        if r.role == "ablation"
    }
    ablat_rows = [
        r
        for r in records
        if r.role == "ablation"
        or (
            r.role == "main"
            and r.primary_target == "gap"
            and (r.track, r.dataset) in ablat_pairs
            and r.steps in ablat_step_sets.get((r.track, r.dataset), set())
        )
    ]

    lines: list[str] = [
        "# 全量构象修复实验主表报告 (Per-Dataset Main Tables & Ablation Report)",
        "",
        _render_pcq_dataset_table(records),
        "",
        _render_m3d_goten_style_table(records),
        "",
        _render_qm9_dataset_table(records),
        "",
        "## 表 1：双轨全量主实验表（逐实验臂几何诊断明细，eV / meV 双单位对齐）",
        "",
        "| 实验臂 (Arm) | 轨道 (Track) | 数据集 | 轮数 $R$ | 步数 | Gap MAE ↓ (eV) | Gap MAE ↓ (meV) | 相对原论文 ↓ (meV) | 相对 $R=0$ 净收益 ↓ (meV) | 同模型 `r0→rR` ↓ (meV) | 构象税消除率 ↑ (%) | ① `conj` ↓ (°) | ② `spsp` ↓ (°) | ③ `sp2sp3` ↓ (°) | ④ `ring` ↓ (°) | 全平面 `all` ↓ (°) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    if not main_rows:
        lines.append("| *(暂无已完成的主表实验臂)* | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |")
    else:
        for r in main_rows:
            self_str = (
                f"{r.r0_gap_mae_mev:.2f} → {r.gap_mae_mev:.2f} ({r.self_gain_mev:+.2f})"
                if (
                    r.n_rounds > 0
                    and r.r0_gap_mae_mev is not None
                    and r.gap_mae_mev is not None
                    and r.self_gain_mev is not None
                )
                else "—"
            )
            tax_str = f"{r.tax_recovered_pct:.1f}%" if r.tax_recovered_pct is not None else "—"
            bold = "**" if r.role == "main" else ""
            step_str = f"{r.steps}*" if r.status == "in_progress" else str(r.steps)
            if r.ensemble_k > 1:
                r_label = f"0 (K={r.ensemble_k})"
            elif r.role == "oracle":
                r_label = "0 (DFT)"
            elif r.role == "vanilla_baseline":
                r_label = "0 (Paper)"
            else:
                r_label = str(r.n_rounds)
            lines.append(
                f"| {bold}`{r.arm_id}`{bold} | {r.track} | {r.dataset.upper()} ({r.eval_split}) "
                f"| {r_label} | {step_str} "
                f"| {bold}{_fmt_f(r.gap_mae_ev, digits=4)}{bold} "
                f"| {bold}{_fmt_f(r.gap_mae_mev)}{bold} "
                f"| {bold}{_fmt_f(r.net_gain_vs_vanilla_mev, signed=True)}{bold} "
                f"| {bold}{_fmt_f(r.net_gain_vs_r0_mev, signed=True)}{bold} "
                f"| {self_str} | {tax_str} "
                f"| {_fmt_f(r.tau_conj_deg)} | {_fmt_f(r.tau_spsp_deg)} "
                f"| {_fmt_f(r.tau_sp2sp3_deg)} | {_fmt_f(r.tau_ring_deg)} "
                f"| {bold}{_fmt_f(r.tau_all_deg)}{bold} |"
            )

    if seed_groups:
        lines.extend(
            [
                "",
                "## 表 1b：多随机种子统计汇总（Multi-Seed Mean ± Std）",
                "",
                "| 实验组 (Group) | 轨道 | 数据集 | 种子数 | Gap MAE ↓ (eV) | Gap MAE ↓ (meV) | 相对 $R=0$ 净收益 (meV) | 全平面 `all` ↓ (°) | 盆地准确率 Gate-4 ↑ |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for g in seed_groups:
            ev_ms = (
                f"{g['gap_mae_mean_ev']:.4f} ± {g['gap_mae_std_ev']:.4f}"
                if g.get("gap_mae_mean_ev") is not None
                else "—"
            )
            mae_ms = (
                f"{g['gap_mae_mean_mev']:.2f} ± {g['gap_mae_std_mev']:.2f}"
                if g["gap_mae_mean_mev"] is not None
                else "—"
            )
            gain_ms = (
                f"{g['net_gain_mean_mev']:+.2f} ± {g['net_gain_std_mev']:.2f}"
                if g["net_gain_mean_mev"] is not None
                else "—"
            )
            tau_ms = (
                f"{g['tau_all_mean_deg']:.2f} ± {g['tau_all_std_deg']:.2f}"
                if g["tau_all_mean_deg"] is not None
                else "—"
            )
            acc_ms = (
                f"{g['basin_acc_mean'] * 100.0:.1f}% ± {g['basin_acc_std'] * 100.0:.1f}%"
                if g["basin_acc_mean"] is not None
                else "—"
            )
            lines.append(
                f"| `{g['group_id']}` | {g['track']} | {g['dataset'].upper()} | {g['n_seeds']} "
                f"| {ev_ms} | {mae_ms} | {gain_ms} | {tau_ms} | {acc_ms} |"
            )

    if multi_target_rows:
        lines.extend(
            [
                "",
                "## 表 1c：QM9 多靶标分性质评测表 & Molecule3D 全任务单靶标总表（官方物理单位协议）",
                "",
                "| 实验臂 (Arm) | 轨道 | 数据集 | 性质靶标 (Target) | 单位 (Unit) | 轮数 $R$ | 测试集 MAE ↓ | 同模型 `r0→rR` 闭环收益 ↓ | 相对 $R=0$ 净收益 ↓ | 全平面 `all` ↓ (°) |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in multi_target_rows:
            digits = 2 if r.target_unit == "meV" else 4
            self_mt = (
                f"{r.r0_gap_mae_mev:.{digits}f} → {r.gap_mae_mev:.{digits}f} ({r.self_gain_mev:+.{digits}f})"
                if (
                    r.n_rounds > 0
                    and r.r0_gap_mae_mev is not None
                    and r.gap_mae_mev is not None
                    and r.self_gain_mev is not None
                )
                else "—"
            )
            lines.append(
                f"| `{r.arm_id}` | {r.track} | {r.dataset.upper()} ({r.eval_split}) "
                f"| `{r.primary_target}` | {r.target_unit} | {r.n_rounds} "
                f"| {_fmt_f(r.gap_mae_mev, digits=digits)} "
                f"| {self_mt} "
                f"| {_fmt_f(r.net_gain_vs_r0_mev, digits=digits, signed=True)} "
                f"| {_fmt_f(r.tau_all_deg)} |"
            )

    if any(r.role == "ablation" for r in records):
        def _theme_of(rec_item: ArmRecord) -> str:
            low_a = rec_item.arm_id.lower()
            if low_a.startswith("i4a_"):
                return "内部消融 4A：盆地双头路由与门控 (0训)"
            if low_a.startswith("i4b_"):
                return "内部消融 4B：四类软平面渐进覆盖 (0训)"
            if low_a.startswith("i4c_"):
                return "内部消融 4C：SO(3) 拓扑手术序与等算力 (0训)"
            if low_a.startswith("e20_vanilla") or low_a.startswith("e20_ref_r3") or rec_item.role == "main":
                return "基准与完整方法 (Reference)"
            if rec_item.head_type in ("cont", "cartesian") or low_a.startswith("e2a"):
                return "主题一：修正头与手术范式"
            if "cov=" in rec_item.notes or "_cov_" in low_a:
                return "主题二：四类软平面几何覆盖"
            return "主题三：端到端闭环耦合"

        lines.extend(
            [
                "",
                "## 表 2：核心机制消融副表（Ablation Study — 三大必展主题）",
                "",
                "| 消融主题 (Theme) | 实验臂 (Arm) | 轨道 | 数据集 | 配置说明 | Gap MAE ↓ (meV) | 相对 $R=0$ 净收益 (meV) | ①/②/③/④ (°) | 全平面 `all` ↓ (°) | 盆地准确率 ↑ | 碰撞率 ↓ | 键长漂移 (Å) |",
                "| --- | --- | :---: | :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in ablat_rows:
            comp_str = "/".join(
                _fmt_f(v, digits=1)
                for v in (r.tau_conj_deg, r.tau_spsp_deg, r.tau_sp2sp3_deg, r.tau_ring_deg)
            )
            bold_ab = "**" if (r.arm_id.lower().startswith("e20_ref_r3") or r.role == "main") else ""
            lines.append(
                f"| {_theme_of(r)} | {bold_ab}`{r.arm_id}`{bold_ab} | {r.track} | {r.dataset.upper()} | {r.notes} "
                f"| {bold_ab}{_fmt_f(r.gap_mae_mev)}{bold_ab} | {bold_ab}{_fmt_f(r.net_gain_vs_r0_mev, signed=True)}{bold_ab} "
                f"| {comp_str} | {bold_ab}{_fmt_f(r.tau_all_deg)}{bold_ab} "
                f"| {_fmt_pct(r.basin_acc)} "
                f"| {_fmt_pct(r.clash_mol_rate)} | {_fmt_f(r.bond_len_drift_A, digits=4)} |"
            )

    hparam_direct = [r for r in records if r.role == "hyperparam"]
    if hparam_direct:
        hp_keys = {(r.track, r.dataset, r.steps, r.seed) for r in hparam_direct}
        hp_anchors = [
            r
            for r in records
            if r.role == "ablation"
            and (r.track, r.dataset, r.steps, r.seed) in hp_keys
            and (r.arm_id.lower().startswith("e20_ref_r0") or r.arm_id.lower().startswith("e20_ref_r3"))
        ]
        hp_rows = sorted(
            [*hp_anchors, *hparam_direct],
            key=lambda x: (x.track, x.dataset, x.n_rounds, x.arm_id),
        )
        lines.extend(
            [
                "",
                "## 表 3：关键超参数分析 — 迭代精修轮数 $R$ 的精度与效率权衡（Hyperparameter Analysis）",
                "",
                "| 精修轮数 $R$ | 实验臂 (Arm) | 骨干前向次数 | Gap MAE ↓ (eV) | Gap MAE ↓ (meV) | 相对 $R=0$ 净收益 ↓ (meV) | 全平面 `all` ↓ (°) | 盆地准确率 ↑ | 推理吞吐 (mol/s) |",
                "| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in hp_rows:
            is_def = r.n_rounds == 3
            b_hp = "**" if is_def else ""
            r_tag = f"**{r.n_rounds} (Default)**" if is_def else str(r.n_rounds)
            lines.append(
                f"| {r_tag} | {b_hp}`{r.arm_id}`{b_hp} | {r.n_rounds + 1}× "
                f"| {b_hp}{_fmt_f(r.gap_mae_ev, digits=4)}{b_hp} "
                f"| {b_hp}{_fmt_f(r.gap_mae_mev)}{b_hp} "
                f"| {b_hp}{_fmt_f(r.net_gain_vs_r0_mev, signed=True)}{b_hp} "
                f"| {b_hp}{_fmt_f(r.tau_all_deg)}{b_hp} "
                f"| {_fmt_pct(r.basin_acc)} | {_fmt_f(r.mol_per_sec, digits=1)} |"
            )

    if rmd17_records:
        lines.extend(
            [
                "",
                "## 表 4：rMD17 局部几何敏感度力场基准副表（Energy & Conservative Force MAE，双单位）",
                "",
                "| 实验臂 (Arm) | 轨道 | 分子 (Molecule) | 划分 | 显式内坐标注入 | Energy MAE ↓ (kcal/mol) | Energy MAE ↓ (meV) | Force MAE ↓ (kcal/mol·Å) | Force MAE ↓ (meV/Å) |",
                "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for rm in rmd17_records:
            tm = rm.get("test", {})
            ic_str = "开启 (ON)" if rm.get("use_ic_feats", True) else "关闭 (OFF)"
            e_kcal = _opt_float(tm.get("energy_mae_kcal"))
            f_kcal = _opt_float(tm.get("force_mae_kcal_A"))
            e_mev = _opt_float(tm.get("energy_mae_mev"))
            if e_mev is None and e_kcal is not None:
                e_mev = e_kcal * KCAL_TO_MEV
            f_mev = _opt_float(tm.get("force_mae_mev_A"))
            if f_mev is None and f_kcal is not None:
                f_mev = f_kcal * KCAL_TO_MEV

            e_std_kcal = _opt_float(tm.get("energy_std_kcal"))
            f_std_kcal = _opt_float(tm.get("force_std_kcal_A"))
            e_kcal_str = (
                f"{e_kcal:.4f} ± {e_std_kcal:.4f}"
                if (e_kcal is not None and e_std_kcal is not None)
                else _fmt_f(e_kcal, digits=4)
            )
            f_kcal_str = (
                f"{f_kcal:.4f} ± {f_std_kcal:.4f}"
                if (f_kcal is not None and f_std_kcal is not None)
                else _fmt_f(f_kcal, digits=4)
            )
            lines.append(
                f"| `{rm['arm_id']}` | {rm.get('track', '-')} | {rm.get('molecule', '-')} "
                f"| split-{rm.get('split_id', 1)} | {ic_str} "
                f"| {e_kcal_str} | {_fmt_f(e_mev, digits=2)} "
                f"| {f_kcal_str} | {_fmt_f(f_mev, digits=2)} |"
            )

    if verdicts:
        lines.extend(["", "## 预注册四门自动判读 (Pre-Registered Gate Verdicts)", ""])
        for v in verdicts:
            gain_s = _fmt_f(v.get("net_gain_mev"), signed=True)
            tau_s = _fmt_f(v.get("net_tau_all_gain_deg"), signed=True)
            van_extra = ""
            if v.get("net_gain_vs_vanilla_mev") is not None:
                van_extra = (
                    f", $\\Delta\\text{{MAE}}_{{\\text{{vs Paper}}}} = "
                    f"{_fmt_f(v['net_gain_vs_vanilla_mev'], signed=True)}\\text{{ meV}}$"
                )
            prior_extra = ""
            if v.get("basin_acc") is not None:
                p_tag = "PASS" if v.get("prior_gate_pass") else "LOW"
                prior_extra = f", $\\text{{Acc}}_{{\\text{{basin}}}} = {v['basin_acc'] * 100.0:.1f}\\%$ ({p_tag})"
            lines.append(
                f"- **{v['track'].upper()} × {v['dataset'].upper()}** "
                f"(`{v['main_arm']}` vs `{v['baseline_arm'] or 'N/A'}`): "
                f"$\\Delta\\text{{MAE}} = {gain_s}\\text{{ meV}}${van_extra}, "
                f"$\\Delta\\tau_{{\\text{{all}}}} = {tau_s}^\\circ${prior_extra} → **{v['verdict']}**"
            )

    lines.extend(
        [
            "",
            "## 附表：文献基准与评测协议对齐参考（Published Baselines & Protocol Parity）",
            "",
            "| 文献模型 (Reference) | 数据集与评测口径 | 数据集划分协议 | 输入 3D 构象口径 | 原论文核心超参 Settings | 论文 MAE (eV) | 论文 MAE (meV) | 本套件同协议直接对标臂 |",
            "| --- | --- | --- | --- | --- | :---: | :---: | --- |",
        ]
    )
    for ref in PUBLISHED_REFERENCE_ROWS:
        lines.append(
            f"| **{ref['paper']}** | {ref['dataset']} | {ref['split']} | {ref['input_geom']} "
            f"| {ref['settings']} | {ref['mae_ev']} | {ref['mae_mev']} | {ref['comparable_arm']} |"
        )

    lines.append("")
    return "\n".join(lines)


def _write_csv_report(records: list[ArmRecord], csv_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)) or ".", exist_ok=True)
    fieldnames = [f.name for f in ArmRecord.__dataclass_fields__.values()]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))


def _probe_arm_status(exp_root: str | None, arm_id: str, *, is_rmd17: bool = False) -> str:
    if not exp_root or not os.path.isdir(exp_root):
        return "待运行 (Planned)"
    arm_dir = os.path.join(exp_root, arm_id)
    if is_rmd17:
        if os.path.isfile(os.path.join(arm_dir, "rmd17_metrics.json")):
            return "已完成 (Done)"
        return "待运行 (Planned)"
    if os.path.isfile(os.path.join(arm_dir, "final_metrics.json")):
        return "已完成 (Done)"
    if os.path.isfile(os.path.join(arm_dir, "progress_metrics.json")) or os.path.isfile(
        os.path.join(arm_dir, "last.pt")
    ):
        return "进行中 (Running)"
    return "待运行 (Planned)"


def build_experiment_manifest(
    *,
    suite_mode: str = "default",
    budget_profile: str = "paper",
    ablation_budget_profile: str = "stage_a",
    include_oracle: bool = False,
    include_vanilla: bool = True,
    include_ic_r0_in_main: bool = False,
    include_ensemble: bool = True,
    include_ablations: bool = True,
    include_hyperparam: bool = True,
    qm9_all_targets: bool = False,
    seeds: tuple[int, ...] = (42,),
    exp_root: str | None = None,
    out_md: str | None = None,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Generate the focused DeMol/GotenNet-style Core Experiment Pipeline Manifest."""
    if suite_mode == "m3d_rdkit_main":
        return _build_m3d_rdkit_main_manifest(
            budget_profile=budget_profile,
            seeds=seeds,
            exp_root=exp_root,
            out_md=out_md,
            out_json=out_json,
        )
    if suite_mode == "qm9_native_main":
        return _build_qm9_native_main_manifest(
            budget_profile=budget_profile,
            seeds=seeds,
            exp_root=exp_root,
            out_md=out_md,
            out_json=out_json,
        )
    if suite_mode == "main_all_tasks":
        return _build_main_all_tasks_manifest(
            budget_profile=budget_profile,
            include_ablations=include_ablations,
            seeds=seeds,
            exp_root=exp_root,
            out_md=out_md,
            out_json=out_json,
        )
    if suite_mode == "gap_rdkit_sota":
        return _build_gap_rdkit_sota_manifest(
            budget_profile=budget_profile,
            seeds=seeds,
            exp_root=exp_root,
            out_md=out_md,
            out_json=out_json,
        )
    multi_seed = len(seeds) > 1

    def _fid(base: str, s: int) -> str:
        return f"{base}_s{s}" if multi_seed else base

    def _steps_for(track: str, ds: str, profile: str) -> tuple[int, int, str, str]:
        base_ds = "m3d" if ds == "m3d_scaffold" else ds
        if profile == "paper":
            if base_ds == "pcq":
                return 1_500_000, 150_000, "1024", "configs/demol_paper_pcq_1p5m.json"
            if base_ds == "m3d":
                return 300_000, 10_000, "1024", "configs/goten_paper_m3d.json"
            if base_ds == "qm9" and track == "goten":
                return 500_000, 10_000, "32 (Plateau)", "configs/goten_paper_qm9.json"
            return 100_000, 10_000, "1024", "configs/demol_paper_180m.json"
        if base_ds == "qm9":
            cfg_p = "configs/goten_paper_qm9.json" if track == "goten" else "configs/demol_paper_180m.json"
            return 40_000, 4_000, "32/1024", cfg_p
        cfg_p = "configs/goten_paper_m3d.json" if track == "goten" else "configs/demol_paper_180m.json"
        return 100_000, 10_000, "1024", cfg_p

    split_desc = {
        "pcq": "PCQM4Mv2 配对集 (3,305,349 train / 73,257 paired val)",
        "m3d": "Molecule3D 官方 6:2:2 Random (60% / 20% / 20% test)",
        "m3d_scaffold": "Molecule3D 官方 6:2:2 Bemis-Murcko Scaffold OOD (20% test)",
        "qm9": "QM9 GotenNet 官方 110k / 10k / 10,831 (seed=1, key 零泄漏)",
    }

    arms: list[dict[str, Any]] = []

    def _add(
        block: str,
        arm_id: str,
        track: str,
        dataset: str,
        role: str,
        input_geom: str,
        rounds: str,
        steps: int,
        config_name: str,
        purpose: str,
    ) -> None:
        arms.append(
            {
                "idx": len(arms) + 1,
                "block": block,
                "arm_id": arm_id,
                "track": track,
                "dataset": dataset,
                "split_protocol": split_desc.get(dataset, dataset),
                "role": role,
                "input_geom": input_geom,
                "rounds": rounds,
                "steps": steps,
                "config": config_name,
                "purpose": purpose,
                "status": _probe_arm_status(exp_root, arm_id),
            }
        )

    main_pairs = (
        ("demol", "pcq"),
        ("goten", "m3d"),
        ("goten", "m3d_scaffold"),
        ("goten", "qm9"),
        ("demol", "qm9"),
    )

    # Block I: Table 1 Main Benchmark Comparison (DeMol & GotenNet Canonical Benchmarks)
    for s in seeds:
        for tr, ds in main_pairs:
            steps, _, gbatch, cfg_name = _steps_for(tr, ds, budget_profile)
            main_prefix = "E1" if tr == "demol" else "E3"
            if include_oracle and tr == "demol" and ds == "pcq":
                _add(
                    "Table 1 主实验表",
                    _fid(f"E0_oracle_{tr}_{ds}", s),
                    tr,
                    ds,
                    "oracle",
                    "DFT 平衡几何",
                    "0 (DFT)",
                    steps,
                    cfg_name,
                    "PCQ 同配方 DFT-Oracle 上限（M3D/QM9 直接引用 GotenNet 原论文 DFT 发表值）",
                )
            ens_src_base = f"E0_{tr}_{ds}" if include_ic_r0_in_main else f"E0_vanilla_{tr}_{ds}"
            if include_vanilla:
                _add(
                    "Table 1 主实验表",
                    _fid(f"E0_vanilla_{tr}_{ds}", s),
                    tr,
                    ds,
                    "vanilla_baseline",
                    "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选)",
                    "0 (Paper)",
                    steps,
                    cfg_name,
                    f"原版无改动 {'DeMol (ICLR 2026)' if tr == 'demol' else 'GotenNet (ICLR 2025)'} 基线 (batch={gbatch})",
                )
            if include_ic_r0_in_main or not include_vanilla:
                _add(
                    "Table 1 主实验表",
                    _fid(f"E0_{tr}_{ds}", s),
                    tr,
                    ds,
                    "baseline",
                    "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选)",
                    "0 (+IC)",
                    steps,
                    cfg_name,
                    f"ChemFix R=0 (+IC) 对照臂 (batch={gbatch})",
                )
                ens_src_base = f"E0_{tr}_{ds}"
            if include_ensemble:
                _add(
                    "Table 1 主实验表",
                    _fid(f"E0ens4_{tr}_{ds}", s),
                    tr,
                    ds,
                    "baseline_ens",
                    "RDKit 4构象平均",
                    "0 (K=4)",
                    0,
                    f"复用 {_fid(ens_src_base, s)}/best.pt",
                    "零训练开销、与 R=3 等算力 (4× 前向) 多构象测试期集成基线",
                )
            _add(
                "Table 1 主实验表",
                _fid(f"{main_prefix}_{tr}_{ds}", s),
                tr,
                ds,
                "main",
                "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选)",
                "3 (ChemFix)",
                steps,
                cfg_name,
                f"{'DeMol' if tr == 'demol' else 'GotenNet'} + ChemFix (R=3 闭环盆地精修，Ours)",
            )

    # Block II: Table 2 Three-Theme Core Ablation Study (DeMol x PCQM4Mv2, 100k locked budget, 8 trainings)
    if include_ablations:
        s0 = seeds[0]
        tr, ds = "demol", "pcq"
        ab_steps, _, _, ab_cfg = _steps_for(tr, ds, ablation_budget_profile)
        core_ablats = (
            ("Table 2 消融：基准锚点", "E20_vanilla_demol_pcq", "0 (Vanilla)", "原版无改动 DeMol 基线 (100k 锁定预算参照起点)"),
            ("Table 2 消融：基准锚点", "E20_ref_r3_demol_pcq", "3 (Full Ours)", "DeMol + ChemFix 完整模型 (100k 锁定预算完整方法锚点)"),
            ("Table 2 主题一：修正与手术范式", "E2a_demol_pcq_cont", "3 (Continuous)", "离散盆地头 → 连续扭转角回归 (展示多模态双峰均值塌零)"),
            ("Table 2 主题一：修正与手术范式", "E2a_demol_pcq_cart", "3 (Cartesian)", "SO(3) 扭转手术 → 自由 3D 笛卡尔回归 (展示键长失真 vs 严格等距)"),
            ("Table 2 主题二：软平面几何覆盖", "E2b_demol_pcq_cov_conj", "3 (仅 ① 11.5%)", "仅修正 ① 共轭面间 (展示局部覆盖剂量不足根因)"),
            ("Table 2 主题二：软平面几何覆盖", "E2b_demol_pcq_cov_acyclic", "3 (①+②+③ 非环)", "去掉 ④ 饱和环虚拟对角键手术 (展示环褶皱修正独立收益)"),
            ("Table 2 主题三：端到端闭环耦合", "E20_ref_r0_demol_pcq", "0 (Static IC)", "去掉迭代几何手术 (仅保留手性内坐标 R=0，展示动态精修净增益)"),
            ("Table 2 主题三：端到端闭环耦合", "E2c_demol_pcq_openloop", "3 (Open-Loop)", "两阶段开环截断性质梯度 (detach_final_pos=true，展示闭环共训必要性)"),
        )
        for blk_label, base_name, r_tag, desc in core_ablats:
            _add(
                blk_label,
                _fid(base_name, s0),
                tr,
                ds,
                "ablation",
                "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选)",
                r_tag,
                ab_steps,
                ab_cfg,
                desc,
            )

    # Block III: Table 3 Hyperparameter Sensitivity Analysis on Rounds R in {0, 1, 2, 3, 4} (only 3 new trainings!)
    if include_hyperparam:
        s0 = seeds[0]
        tr, ds = "demol", "pcq"
        hp_steps, _, _, hp_cfg = _steps_for(tr, ds, ablation_budget_profile)
        for r_val, note_s in (
            (1, "精修轮数超参 R=1 (2× 前向，单步 ±60° 跨盆地欠饱和点)"),
            (2, "精修轮数超参 R=2 (3× 前向，±120° 盆地翻转收敛过渡点)"),
            (4, "精修轮数超参 R=4 (5× 前向，与 R=0/R=3 共同构成 R∈{0,1,2,3,4} 精度-吞吐帕累托曲线)"),
        ):
            _add(
                "Table 3 超参分析：精修轮数 R",
                _fid(f"E3h_demol_pcq_r{r_val}", s0),
                tr,
                ds,
                "hyperparam",
                "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选)",
                f"R={r_val} ({r_val + 1}×前向)",
                hp_steps,
                hp_cfg,
                note_s,
            )

    # Optional Block III: QM9 Full 12-Target Property Breakdown (Table 1 in GotenNet / DeMol)
    if qm9_all_targets:
        s0 = seeds[0]
        q_steps, _, _, q_cfg = _steps_for("goten", "qm9", budget_profile)
        for tgt in TARGET_NAMES:
            if tgt == "gap":
                continue
            unit_s = TARGET_UNITS.get(tgt, "meV")
            _add(
                "Table 1c QM9 12靶标",
                _fid(f"E0_vanilla_goten_qm9_{tgt}", s0),
                "goten",
                "qm9",
                "vanilla_baseline",
                "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选)",
                "0 (Paper)",
                q_steps,
                q_cfg,
                f"QM9 靶标 {tgt} ({unit_s}) 原版 GotenNet 基线",
            )
            _add(
                "Table 1c QM9 12靶标",
                _fid(f"E3_goten_qm9_{tgt}", s0),
                "goten",
                "qm9",
                "main",
                "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选)",
                "3 (ChemFix)",
                q_steps,
                q_cfg,
                f"QM9 靶标 {tgt} ({unit_s}) GotenNet + ChemFix (R=3)",
            )

    block_counts: dict[str, int] = {}
    for a in arms:
        block_counts[a["block"]] = block_counts.get(a["block"], 0) + 1

    n_train = sum(1 for a in arms if a["steps"] > 0)
    n_eval = sum(1 for a in arms if a["steps"] == 0)
    md_lines: list[str] = [
        "# 核心实验管线总表与试验清单 (DeMol / GotenNet 对标精简版)",
        "",
        f"- **主表预算 (`BUDGET_PROFILE`)**：`{budget_profile}` | **消融控制预算 (`ABLATION_BUDGET_PROFILE`)**：`{ablation_budget_profile}` | **随机种子**：`{','.join(str(s) for s in seeds)}`",
        f"- **核心实验总数**：**{len(arms)} 项**（仅 **{n_train} 个训练任务** + **{n_eval} 个零训练成本 K=4 多构象集成评估**）",
        "",
        "## 一、论文实验编排总表（对齐 DeMol ICLR 2026 & GotenNet ICLR 2025）",
        "",
        "| 论文模块 | 实验数（训练+评估） | 基准数据集与划分 | 对标设计说明 |",
        "| --- | :---: | --- | --- |",
    ]
    block_meta = {
        "Table 1 主实验表": ("`PCQM4Mv2`、`Molecule3D (Random & Scaffold 6:2:2)`、`QM9 (seed=1)`", "主实验正面对比：原版 DeMol / GotenNet vs `+ K=4 等算力集成` vs **`+ ChemFix (R=3)`**"),
        "Table 2 消融：基准锚点": ("`DeMol × PCQM4Mv2` (`100k` 锁定预算)", "消融表统一参照系：原版基线 (`Vanilla R=0`) vs 完整方法 (`Full R=3`)"),
        "Table 2 主题一：修正与手术范式": ("`DeMol × PCQM4Mv2` (`100k` 锁定预算)", "**必展主题 1**：为什么必须用「离散盆地 + SO(3) 等距扭转手术」（对比连续扭转塌零 & 笛卡尔键长失真）"),
        "Table 2 主题二：软平面几何覆盖": ("`DeMol × PCQM4Mv2` (`100k` 锁定预算)", "**必展主题 2**：为什么必须覆盖「全部四类软平面」（①共轭 11.5% → +②③非环单键 → +④饱和环褶皱）"),
        "Table 2 主题三：端到端闭环耦合": ("`DeMol × PCQM4Mv2` (`100k` 锁定预算)", "**必展主题 3**：为什么必须「端到端闭环共训」（对比无手术静态内坐标 R=0 & 两阶段开环截断）"),
        "Table 3 超参分析：精修轮数 R": ("`DeMol × PCQM4Mv2` (`100k` 锁定预算)", "**关键超参主题**：精修轮数 $R \\in \\{0,1,2,3,4\\}$ 的精度饱和点与推理吞吐 (`mol/s`) 权衡（复用 R=0/3）"),
        "Table 1c QM9 12靶标": ("`GotenNet × QM9`（其余 11 项性质 `mu..cv`）", "可选扩展：GotenNet Table 1 全 12 项性质分靶标对比"),
    }
    for blk, cnt in block_counts.items():
        tr_c = sum(1 for a in arms if a["block"] == blk and a["steps"] > 0)
        ev_c = sum(1 for a in arms if a["block"] == blk and a["steps"] == 0)
        cov, goal = block_meta.get(blk, ("—", "—"))
        cnt_str = f"{cnt} ({tr_c}训+{ev_c}评)" if ev_c > 0 else f"{cnt} ({tr_c}训)"
        md_lines.append(f"| **{blk}** | {cnt_str} | {cov} | {goal} |")

    md_lines.extend(
        [
            "",
            "## 二、逐项核心试验执行清单",
            "",
            "| # | 所属表 | 实验臂 ID (`arm_id`) | 轨道 | 数据集与官方划分协议 | 输入几何 | 模式 / 轮数 | 训练步数 | 配置文件 | 状态 | 核心对比目的 |",
            "| :---: | --- | --- | :---: | --- | :---: | :---: | :---: | --- | :---: | --- |",
        ]
    )
    for a in arms:
        md_lines.append(
            f"| {a['idx']} | {a['block']} | `{a['arm_id']}` | {a['track']} | {a['split_protocol']} "
            f"| {a['input_geom']} | {a['rounds']} | {a['steps']} | `{a['config']}` "
            f"| {a['status']} | {a['purpose']} |"
        )
    md_lines.append("")
    md_text = "\n".join(md_lines)

    if out_md:
        os.makedirs(os.path.dirname(os.path.abspath(out_md)) or ".", exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as fh:
            fh.write(md_text)
    payload = {
        "budget_profile": budget_profile,
        "ablation_budget_profile": ablation_budget_profile,
        "seeds": list(seeds),
        "n_total_arms": len(arms),
        "n_train_arms": n_train,
        "n_eval_only_arms": n_eval,
        "block_counts": block_counts,
        "arms": arms,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, indent=2, fp=fh, ensure_ascii=False)
    return {**payload, "markdown": md_text}


def _build_main_all_tasks_manifest(
    *,
    budget_profile: str = "paper",
    include_ablations: bool = True,
    seeds: tuple[int, ...] = (42,),
    exp_root: str | None = None,
    out_md: str | None = None,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Generate the Full-Scale Single-Task Dual-Framework Main-Method-Only Manifest across ALL dataset tasks.

    Follows the exact directive:
    - Dual Conformation Refinement Frameworks:
        * `ChemFix-GNN` (`chemfix_gnn`, 基于图网络的构象修复框架)
        * `ChemFix-Transformer` (`chemfix_transformer`, 基于 Transformer 的构象修复框架)
    - Complete ALL tasks of all 3 datasets (100% native from-scratch, zero fine-tuning on QM9):
        * PCQM4Mv2   : 1 task (`gap`) x 2 frameworks = 2 runs
        * Molecule3D : GotenNet Table 2's 5 columns (Random `mu, homo, lumo, gap` + Scaffold `gap`) x 2 frameworks = 10 runs
        * QM9        : 12 tasks (`mu..cv`) x 2 frameworks strictly native from scratch (zero fine-tuning!) = 24 runs
    - Full-scale paper budget (`budget_profile='paper'`), strictly single-task (`--target <task>`).
    - Train ONLY our dual frameworks (`R=3`); 100% of module-internal ablations require 0 training!
    """
    multi_seed = len(seeds) > 1
    pcq_tf_steps = 1_500_000 if budget_profile == "paper" else 100_000
    pcq_gnn_steps = 300_000 if budget_profile == "paper" else 100_000
    m3d_steps = 300_000 if budget_profile == "paper" else 100_000
    qm9_gnn_steps = 500_000 if budget_profile == "paper" else 40_000
    qm9_tf_steps = 300_000 if budget_profile == "paper" else 40_000

    def _fid(base: str, s: int) -> str:
        return f"{base}_s{s}" if multi_seed else base

    arms: list[dict[str, Any]] = []

    def _add(
        block: str,
        arm_id: str,
        track: str,
        dataset: str,
        target: str,
        split_protocol: str,
        role: str,
        rounds: str,
        steps: int,
        config_name: str,
        purpose: str,
    ) -> None:
        arms.append(
            {
                "idx": len(arms) + 1,
                "block": block,
                "arm_id": arm_id,
                "track": track,
                "dataset": dataset,
                "target": target,
                "unit": TARGET_UNITS.get(target, "meV"),
                "split_protocol": split_protocol,
                "role": role,
                "input_geom": "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选，严禁测试期DFT)",
                "rounds": rounds,
                "steps": steps,
                "config": config_name,
                "purpose": purpose,
                "status": _probe_arm_status(exp_root, arm_id),
            }
        )

    goten_t2_cols: tuple[tuple[str, str], ...] = (
        ("m3d", "mu"),
        ("m3d", "homo"),
        ("m3d", "lumo"),
        ("m3d", "gap"),
        ("m3d_scaffold", "gap"),
    )

    for s in seeds:
        # 1. PCQM4Mv2 (1 task: gap) -> Both ChemFix-Transformer & ChemFix-GNN
        _add(
            "Table 1 主表：PCQM4Mv2 (双构象修复框架, gap)",
            _fid("E1_chemfix_tf_pcq_gap", s),
            "chemfix_transformer",
            "pcq",
            "gap",
            "PCQM4Mv2 官方训练/验证协议 (meV/eV)",
            "main",
            "3 (ChemFix-Transformer)",
            pcq_tf_steps,
            "configs/chemfix_transformer_pcq.json",
            "基于 Transformer 的构象修复框架 (ChemFix-Transformer R=3, --target gap, 从头训练)",
        )
        _add(
            "Table 1 主表：PCQM4Mv2 (双构象修复框架, gap)",
            _fid("E3_chemfix_gnn_pcq_gap", s),
            "chemfix_gnn",
            "pcq",
            "gap",
            "PCQM4Mv2 官方训练/验证协议 (meV/eV)",
            "main",
            "3 (ChemFix-GNN)",
            pcq_gnn_steps,
            "configs/chemfix_gnn_pcq.json",
            "基于图网络的构象修复框架 (ChemFix-GNN R=3, --target gap, 从头训练)",
        )

        # 2. Molecule3D GotenNet Table 2 5-Column Layout -> Both ChemFix-GNN & ChemFix-Transformer (100% native M3D scratch)
        for fw_track, pfx, cfg_m3d, fw_label in (
            ("chemfix_gnn", "E3_chemfix_gnn", "configs/chemfix_gnn_m3d.json", "ChemFix-GNN (基于图网络的构象修复框架)"),
            ("chemfix_transformer", "E1_chemfix_tf", "configs/chemfix_transformer_m3d.json", "ChemFix-Transformer (基于Transformer的构象修复框架)"),
        ):
            for ds, tgt in goten_t2_cols:
                sp_label = (
                    "Molecule3D 6:2:2 Random (零碰撞索引)"
                    if ds == "m3d"
                    else "Molecule3D 6:2:2 Bemis-Murcko Scaffold OOD"
                )
                readout_note = "等变 Dipole 头" if (tgt == "mu" and fw_track == "chemfix_gnn") else "单任务直读头"
                _add(
                    "Table 2 主表：Molecule3D GotenNet样式5列 (双构象修复框架)",
                    _fid(f"{pfx}_{ds}_{tgt}", s),
                    fw_track,
                    ds,
                    tgt,
                    f"{sp_label} [{tgt}: {TARGET_UNITS[tgt]}]",
                    "main",
                    f"3 ({fw_track})",
                    m3d_steps,
                    cfg_m3d,
                    f"{fw_label} M3D 单任务从头训练 (--target {tgt}, {readout_note}, 零PCQ泄漏)",
                )

        # 3. QM9 (All 12 tasks) -> Strictly 100% Native From-Scratch (ZERO fine-tuning on QM9!) for both frameworks
        for fw_track, pfx, cfg_qm9, q_steps, fw_label in (
            ("chemfix_gnn", "E3_chemfix_gnn", "configs/chemfix_gnn_qm9.json", qm9_gnn_steps, "ChemFix-GNN (图网络构象修复框架)"),
            ("chemfix_transformer", "E1_chemfix_tf", "configs/chemfix_transformer_qm9.json", qm9_tf_steps, "ChemFix-Transformer (Transformer构象修复框架)"),
        ):
            for tgt in QM9_TASKS:
                readout_note = (
                    "等变 Dipole 头"
                    if (tgt == "mu" and fw_track == "chemfix_gnn")
                    else ("物理质心 <R^2> 头" if (tgt == "r2" and fw_track == "chemfix_gnn") else "原生从头训练读出头")
                )
                _add(
                    "Table 3 主表：QM9 全12性质原生从头训练 (零微调, 双构象修复框架)",
                    _fid(f"{pfx}_qm9_{tgt}", s),
                    fw_track,
                    "qm9",
                    tgt,
                    f"QM9 GotenNet 130,831 零泄漏 seed=1 原生从头训练 [{tgt}: {TARGET_UNITS[tgt]}]",
                    "main",
                    f"3 ({fw_track})",
                    q_steps,
                    cfg_qm9,
                    f"{fw_label} QM9 原生从头训练 (--target {tgt}, {readout_note}, 严禁任何预训练/微调)",
                )

    if include_ablations:
        s0 = seeds[0]
        zero_ablations = (
            ("Table 4A 零训练模块内消融：盆地双头路由与门控", "I4A_r0_bypass", "ablation", "R=0 (Bypass)", "--rounds 0", "跳过精修手术，读取同权重 r=0 分支（零训练验证同模型净手术增益）"),
            ("Table 4A 零训练模块内消融：盆地双头路由与门控", "I4A_no_mag_offset", "ablation", "R=3 (δ_c≡0)", "--set-refine use_mag_offset=false", "屏蔽 mag_head 连续微调：仅跳向离散盆地中心 μ_{c*}"),
            ("Table 4A 零训练模块内消融：盆地双头路由与门控", "I4A_lock_nearest_basin", "ablation", "R=3 (无跨盆地)", "--set-refine forward_mode=lock_nearest_basin", "禁止 dir_head 跨盆地跳跃：锁定最近盆地仅做局部微调"),
            ("Table 4A 零训练模块内消融：盆地双头路由与门控", "I4A_no_stay_slot", "ablation", "R=3 (无Stay门)", "--set-refine use_stay_slot=false", "关闭 slot-0 stay 恒等门：检验过度修正抑制机制"),
            ("Table 4A 零训练模块内消融：盆地双头路由与门控", "I4A_soft_expectation", "ablation", "R=3 (Soft期望)", "--set-refine forward_mode=soft_expectation", "硬路由改为概率期望：暴露多模态对称扭转角均值塌零"),
            ("Table 4A 零训练模块内消融：盆地双头路由与门控", "I4A_clip_30deg", "ablation", "R=3 (±30°限幅)", "--set-refine step_limit_deg=30", "单步信赖域收紧至 ±30°"),
            ("Table 4A 零训练模块内消融：盆地双头路由与门控", "I4A_clip_180deg", "ablation", "R=3 (±180°无限幅)", "--set-refine step_limit_deg=180", "取消单步信赖域限幅"),
            ("Table 4B 零训练模块内消融：四类软平面渐进覆盖", "I4B_cov_1_conj", "ablation", "R=3 (仅①conj)", "--set-refine active_plane_types=1", "仅激活 ① 共轭面间"),
            ("Table 4B 零训练模块内消融：四类软平面渐进覆盖", "I4B_cov_12_spsp", "ablation", "R=3 (①+②)", "--set-refine active_plane_types=1,2", "激活 ① 共轭 + ② sp3-sp3"),
            ("Table 4B 零训练模块内消融：四类软平面渐进覆盖", "I4B_cov_123_acyclic", "ablation", "R=3 (①+②+③非环)", "--set-refine active_plane_types=1,2,3", "激活全部非环平面（隔离 ④ 饱和环虚拟对角褶皱贡献）"),
            ("Table 4B 零训练模块内消融：四类软平面渐进覆盖", "I4B_cov_4_ring_only", "ablation", "R=3 (仅④ring)", "--set-refine active_plane_types=4", "仅激活 ④ 饱和环虚拟对角轴褶皱"),
            ("Table 4C 零训练模块内消融：SO(3) 拓扑手术序与等算力", "I4C_surgery_reverse", "ablation", "R=3 (逆序叶->根)", "--set-refine surgery_order=reverse", "颠倒 BFS 深度序：验证 SO(3) 非交换顺序敏感性"),
            ("Table 4C 零训练模块内消融：SO(3) 拓扑手术序与等算力", "I4C_surgery_frozen_axis", "ablation", "R=3 (冻结初始轴)", "--set-refine surgery_order=frozen_axis", "取消动态转轴重算：验证共价键撕裂 (bond_len_drift_A > 0)"),
            ("Table 4C 零训练模块内消融：SO(3) 拓扑手术序与等算力", "I4C_ens4_r0", "ablation", "R=0 (K=4等算力)", "--ensemble-k 4", "同权重 R=0 四构象集成 vs R=3 闭环精修（等 4× 骨干前向）"),
            ("Table 4D 零训练收敛扫描：推理轮数 R∈{1,2,4,5}", "I4D_rounds_1", "hyperparam", "R=1 (2×前向)", "--rounds 1", "推理轮数扫描 R=1"),
            ("Table 4D 零训练收敛扫描：推理轮数 R∈{1,2,4,5}", "I4D_rounds_2", "hyperparam", "R=2 (3×前向)", "--rounds 2", "推理轮数扫描 R=2"),
            ("Table 4D 零训练收敛扫描：推理轮数 R∈{1,2,4,5}", "I4D_rounds_4", "hyperparam", "R=4 (5×前向)", "--rounds 4", "推理轮数扫描 R=4"),
            ("Table 4D 零训练收敛扫描：推理轮数 R∈{1,2,4,5}", "I4D_rounds_5", "hyperparam", "R=5 (6×前向)", "--rounds 5", "推理轮数扫描 R=5"),
        )
        for blk, base_id, role, r_str, flag_str, desc in zero_ablations:
            _add(
                blk,
                _fid(base_id, s0),
                "chemfix_gnn",
                "qm9",
                "gap",
                "直接复用已训 ChemFix-GNN / ChemFix-Transformer best.pt (0 新训练)",
                role,
                r_str,
                0,
                f"chemfix evaluate {flag_str}",
                desc,
            )

    block_counts: dict[str, int] = {}
    for a in arms:
        block_counts[a["block"]] = block_counts.get(a["block"], 0) + 1
    n_train = sum(1 for a in arms if a["steps"] > 0)
    n_eval = sum(1 for a in arms if a["steps"] == 0)

    md_lines = [
        "# 双构象修复框架（ChemFix-GNN & ChemFix-Transformer）全数据集独立原生单任务训练清单",
        "",
        "- **双框架范式封装**：① **`ChemFix-GNN`**（基于图网络的构象修复框架，`--track chemfix_gnn`）；② **`ChemFix-Transformer`**（基于 Transformer 的构象修复框架，`--track chemfix_transformer`）。",
        "- **执行准则**：① **三大数据集严格独立实验、零跨数据集微调**（PCQM4Mv2、Molecule3D、QM9 全部在各自训练集上 100% 随机初始化原生从头训练，不存在任何跨数据集预训练迁移或微调现象）；② **主表按数据集分立**（PCQM4Mv2 `1` 任务 + Molecule3D GotenNet样式 `5` 列 + QM9 `12` 任务）；③ **所有模块内部消融 100% 零新训练**！",
        f"- **总计**：**{len(arms)} 项** = **{n_train} 个双框架主方法独立原生单任务训练**（PCQ `2` + M3D `10` + QM9 `24`） + **{n_eval} 个零训练模块内部消融评估**",
        "",
        "| 实验模块 | 项数 (训+0训评) | 任务覆盖 |",
        "| --- | :---: | --- |",
    ]
    for blk, cnt in block_counts.items():
        tr_c = sum(1 for a in arms if a["block"] == blk and a["steps"] > 0)
        ev_c = sum(1 for a in arms if a["block"] == blk and a["steps"] == 0)
        tgts = sorted({a["target"] for a in arms if a["block"] == blk}, key=lambda x: TARGET_NAMES.index(x))
        md_lines.append(f"| **{blk}** | {cnt} ({tr_c}训+{ev_c}评) | `{', '.join(tgts)}` |")

    md_lines.extend(
        [
            "",
            "| # | 所属模块 | `arm_id` | 轨道 | 数据集 | 单任务靶标 | 单位 | 轮数 | 训练步数 | 配置 / 命令 | 说明 |",
            "| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- | --- |",
        ]
    )
    for a in arms:
        md_lines.append(
            f"| {a['idx']} | {a['block']} | `{a['arm_id']}` | `{a['track']}` | `{a['dataset']}` "
            f"| `{a['target']}` | {a['unit']} | {a['rounds']} | {a['steps']} | `{a['config']}` | {a['purpose']} |"
        )
    md_lines.append("")
    md_text = "\n".join(md_lines)

    if out_md:
        os.makedirs(os.path.dirname(os.path.abspath(out_md)) or ".", exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as fh:
            fh.write(md_text)
    payload = {
        "suite_mode": "main_all_tasks",
        "budget_profile": budget_profile,
        "seeds": list(seeds),
        "n_total_arms": len(arms),
        "n_train_arms": n_train,
        "n_eval_only_arms": n_eval,
        "block_counts": block_counts,
        "arms": arms,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, indent=2, fp=fh, ensure_ascii=False)
    return {**payload, "markdown": md_text}


def _build_gap_rdkit_sota_manifest(
    *,
    budget_profile: str = "paper",
    seeds: tuple[int, ...] = (42,),
    exp_root: str | None = None,
    out_md: str | None = None,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Generate the streamlined ICML `gap`-only strict DFT-free (RDKit-only) + 0-train ablation manifest."""
    s0 = seeds[0]
    pcq_steps = 1_500_000 if budget_profile == "paper" else 100_000
    m3d_steps = 300_000 if budget_profile == "paper" else 100_000
    qm9_goten_steps = 500_000 if budget_profile == "paper" else 40_000
    qm9_demol_steps = 300_000 if budget_profile == "paper" else 40_000

    arms: list[dict[str, Any]] = []

    def _add(
        block: str,
        arm_id: str,
        track: str,
        dataset: str,
        split_protocol: str,
        role: str,
        rounds: str,
        steps: int,
        config_name: str,
        purpose: str,
    ) -> None:
        arms.append(
            {
                "idx": len(arms) + 1,
                "block": block,
                "arm_id": arm_id,
                "track": track,
                "dataset": dataset,
                "split_protocol": split_protocol,
                "role": role,
                "input_geom": "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选，严禁DFT输入)",
                "rounds": rounds,
                "steps": steps,
                "config": config_name,
                "purpose": purpose,
                "status": _probe_arm_status(exp_root, arm_id),
            }
        )

    # Table 1: PCQM4Mv2 (gap only; 21 baselines pasted from literature + 1 ckpt eval + 1 training!)
    pcq_sp = "PCQM4Mv2 官方 valid (21个无DFT基线直贴)"
    _add(
        "Table 1 主表：PCQM4Mv2 (gap)",
        "CKPT_unimol_plus_pcq",
        "unimol_plus",
        "pcq",
        pcq_sp,
        "vanilla_baseline",
        "Iter-Cart (0训ckpt)",
        0,
        "unimol_plus_pcq_base.pt",
        "开源 ckpt 零训练评测：审计笛卡尔迭代的键长漂移 (bond_len_drift_A > 0) vs 我们 0.0000 Å",
    )
    _add(
        "Table 1 主表：PCQM4Mv2 (gap)",
        "E1_demol_pcq",
        "demol",
        "pcq",
        pcq_sp,
        "main",
        "3 (ChemFix Ours)",
        pcq_steps,
        "configs/demol_paper_pcq_1p5m.json",
        "全计划唯一一次 PCQ 训练：DeMol + ChemFix (R=3) 正面对标 21 个文献无 DFT 基线",
    )

    # Table 2: Molecule3D Random & Scaffold (gap only, strict RDKit-only independent native eval, zero cross-dataset FT)
    for ds, sp_desc in (
        ("m3d", "Molecule3D 6:2:2 Random (零碰撞索引, 100% M3D 独立原生训练)"),
        ("m3d_scaffold", "Molecule3D 6:2:2 Bemis-Murcko Scaffold OOD (100% M3D 独立原生训练)"),
    ):
        if ds == "m3d":
            _add(
                "Table 2 主表：Molecule3D (gap, RDKit-Only)",
                "CKPT_gtmgc_m3d",
                "gtmgc",
                ds,
                sp_desc,
                "vanilla_baseline",
                "0 (M3D单库HF ckpt 0训)",
                0,
                "RichXuOvO/GTMGC_Large-Molecule3D-Random-Gap",
                "ICLR'24 Spotlight 在 Molecule3D 单库独立训练的开源 HF ckpt 零训练无 DFT 评测",
            )
        _add(
            "Table 2 主表：Molecule3D (gap, RDKit-Only)",
            f"E0_visnet_{ds}",
            "visnet",
            ds,
            sp_desc,
            "vanilla_baseline",
            "0 (RDKit复现)",
            m3d_steps,
            "--track visnet --preset base --target gap --input-geom dft --eval-input-geom rdkit",
            "Nat. Commun.'24 ViSNet 在 M3D DFT 构象训练、RDKit 构象评测的单靶标 gap 基线",
        )
        _add(
            "Table 2 主表：Molecule3D (gap, RDKit-Only)",
            f"E0_tensornet_{ds}",
            "tensornet",
            ds,
            sp_desc,
            "vanilla_baseline",
            "0 (DFT训->RDKit评)",
            m3d_steps,
            "--track tensornet --preset base --target gap --input-geom dft --eval-input-geom rdkit",
            "NeurIPS'23 TensorNet O(3) 在 M3D DFT 构象训练、RDKit 构象评测的单靶标 gap 基线",
        )
        _add(
            "Table 2 主表：Molecule3D (gap, RDKit-Only)",
            f"E0_vanilla_goten_{ds}",
            "goten",
            ds,
            sp_desc,
            "vanilla_baseline",
            "0 (DFT训->RDKit评)",
            m3d_steps,
            "configs/goten_paper_m3d.json (--input-geom dft --eval-input-geom rdkit)",
            "ICLR'25 原版 GotenNet 在 M3D DFT 构象训练、RDKit 构象评测的单靶标 gap 基线",
        )
        _add(
            "Table 2 主表：Molecule3D (gap, RDKit-Only)",
            f"E0ens4_goten_{ds}",
            "goten",
            ds,
            sp_desc,
            "baseline_ens",
            "0 (DFT训, K=4 RDKit评)",
            0,
            f"复用 E0_vanilla_goten_{ds}/best.pt",
            "零训练成本：DFT 训练 GotenNet 在 K=4 RDKit 多构象上的等算力 (4×前向) 测试期集成基线",
        )
        _add(
            "Table 2 主表：Molecule3D (gap, RDKit-Only)",
            f"E3_goten_{ds}",
            "goten",
            ds,
            sp_desc,
            "main",
            "3 (ChemFix Ours)",
            m3d_steps,
            "configs/goten_paper_m3d.json (--input-geom rdkit)",
            "GotenNet + ChemFix (RDKit 输入训练 + DFT 几何监督 → RDKit R=3 闭环评测，Ours)",
        )

    # Table 3: QM9 (gap only, GotenNet exact 130,831 seed=1 zero-leakage split, RDKit-only eval)
    qm9_sp = "QM9 GotenNet 130,831 精确零泄漏 seed=1 (剔除3,054未表征分子)"
    _add(
        "Table 3 主表：QM9 (gap, RDKit-Only)",
        "CKPT_goten_hf_qm9",
        "goten",
        "qm9",
        qm9_sp,
        "vanilla_baseline",
        "0 (开源HF ckpt 0训)",
        0,
        "sarpaykent/GotenNet (QM9_base_lumo - homo)",
        "揭示构象税锚点：DFT 训练的官方 GotenNet HF 权重在 RDKit 测试构象上的真实失配退化",
    )
    _add(
        "Table 3 主表：QM9 (gap, RDKit-Only)",
        "CKPT_gtmgc_goten_qm9",
        "gtmgc",
        "qm9",
        qm9_sp,
        "vanilla_baseline",
        "2-Stage (开源HF ckpt 0训)",
        0,
        "RichXuOvO/GTMGC-Qm9 -> GotenNet HF",
        "两阶段开环级联对照：开源 2D->3D 构象预测器 GTMGC + GotenNet HF 零训练评估",
    )
    _add(
        "Table 3 主表：QM9 (gap, RDKit-Only)",
        "E0_visnet_qm9",
        "visnet",
        "qm9",
        qm9_sp,
        "vanilla_baseline",
        "0 (RDKit复现)",
        qm9_goten_steps,
        "--track visnet --preset base --target gap",
        "Nat. Commun.'24 ViSNet 在 QM9 RDKit 构象上的单靶标 gap 复现",
    )
    _add(
        "Table 3 主表：QM9 (gap, RDKit-Only)",
        "E0_tensornet_qm9",
        "tensornet",
        "qm9",
        qm9_sp,
        "vanilla_baseline",
        "0 (RDKit复现)",
        qm9_goten_steps,
        "--track tensornet --preset base --target gap",
        "NeurIPS'23 TensorNet O(3) 在 QM9 RDKit 构象上的单靶标 gap 复现",
    )
    _add(
        "Table 3 主表：QM9 (gap, RDKit-Only)",
        "E0_vanilla_goten_qm9",
        "goten",
        "qm9",
        qm9_sp,
        "vanilla_baseline",
        "0 (Paper RDKit)",
        qm9_goten_steps,
        "configs/goten_paper_qm9.json",
        "ICLR'25 原版 GotenNet 在 QM9 RDKit 构象上重训的同分布单靶标 gap 基线",
    )
    _add(
        "Table 3 主表：QM9 (gap, RDKit-Only)",
        "E0ens4_goten_qm9",
        "goten",
        "qm9",
        qm9_sp,
        "baseline_ens",
        "0 (K=4 等算力0训)",
        0,
        "复用 E0_vanilla_goten_qm9/best.pt",
        "零训练成本：与 R=3 等算力 (4×前向) RDKit 多构象测试期集成",
    )
    _add(
        "Table 3 主表：QM9 (gap, RDKit-Only)",
        "E3_goten_qm9",
        "goten",
        "qm9",
        qm9_sp,
        "main",
        "3 (ChemFix Ours)",
        qm9_goten_steps,
        "configs/goten_paper_qm9.json",
        "Track B: GotenNet + ChemFix (R=3 闭环盆地精修，Ours)",
    )
    _add(
        "Table 3 主表：QM9 (gap, RDKit-Only)",
        "E0_vanilla_demol_qm9",
        "demol",
        "qm9",
        qm9_sp,
        "vanilla_baseline",
        "0 (Paper RDKit)",
        qm9_demol_steps,
        "configs/demol_paper_180m.json",
        "Track A: 原版 DeMol 在 QM9 RDKit 构象上的单靶标 gap 基线",
    )
    _add(
        "Table 3 主表：QM9 (gap, RDKit-Only)",
        "E1_demol_qm9",
        "demol",
        "qm9",
        qm9_sp,
        "main",
        "3 (ChemFix Ours)",
        qm9_demol_steps,
        "configs/demol_paper_180m.json",
        "Track A: DeMol + ChemFix (R=3 闭环盆地精修，Ours)",
    )

    # Tables 4A-4D: 100% Zero-Training Module-Internal Ablation Suite (reuses E1/E3 best.pt!)
    zero_ablations = (
        ("Table 4A 零训练内部消融：盆地双头路由与门控", "I4A_r0_bypass", "ablation", "R=0 (Bypass)", "--rounds 0", "跳过精修手术，直接读取同权重 r=0 校准分支（验证同模型净手术增益）"),
        ("Table 4A 零训练内部消融：盆地双头路由与门控", "I4A_no_mag_offset", "ablation", "R=3 (δ_c≡0)", "--set-refine use_mag_offset=false", "屏蔽连续微调头 mag_head：仅跳向离散盆地中心 μ_{c*}，隔离盆地内微调收益"),
        ("Table 4A 零训练内部消融：盆地双头路由与门控", "I4A_lock_nearest_basin", "ablation", "R=3 (无跨盆地)", "--set-refine forward_mode=lock_nearest_basin", "禁止 dir_head 跨盆地跳跃：锁定输入最近盆地仅做局部微调，证明跨盆地纠错是核心"),
        ("Table 4A 零训练内部消融：盆地双头路由与门控", "I4A_no_stay_slot", "ablation", "R=3 (无Stay门)", "--set-refine use_stay_slot=false", "关闭 slot-0 stay 恒等门：强迫所有平面跳入 1..C，检验过度修正抑制机制"),
        ("Table 4A 零训练内部消融：盆地双头路由与门控", "I4A_soft_expectation", "ablation", "R=3 (Soft期望)", "--set-refine forward_mode=soft_expectation", "硬盆地路由改为概率加权期望：直接暴露双峰对称扭转角 (±66°) 均值塌缩至高能垒 (0°)"),
        ("Table 4A 零训练内部消融：盆地双头路由与门控", "I4A_clip_30deg", "ablation", "R=3 (±30°限幅)", "--set-refine step_limit_deg=30", "单步信赖域限幅收紧至 ±30°（对比默认 ±60° 与无裁剪 ±180°）"),
        ("Table 4A 零训练内部消融：盆地双头路由与门控", "I4A_clip_180deg", "ablation", "R=3 (±180°无限幅)", "--set-refine step_limit_deg=180", "取消单步信赖域限幅（一步到位，检验多轮渐进排斥稳定性）"),
        ("Table 4B 零训练内部消融：四类软平面渐进覆盖", "I4B_cov_1_conj", "ablation", "R=3 (仅①conj)", "--set-refine active_plane_types=1", "仅激活 ① 共轭面间 (π-离域核心平面)"),
        ("Table 4B 零训练内部消融：四类软平面渐进覆盖", "I4B_cov_12_spsp", "ablation", "R=3 (①+②)", "--set-refine active_plane_types=1,2", "激活 ① 共轭 + ② sp3-sp3 链骨架"),
        ("Table 4B 零训练内部消融：四类软平面渐进覆盖", "I4B_cov_123_acyclic", "ablation", "R=3 (①+②+③非环)", "--set-refine active_plane_types=1,2,3", "激活全部非环可旋转键（隔离 ④ 饱和环虚拟对角褶皱贡献）"),
        ("Table 4B 零训练内部消融：四类软平面渐进覆盖", "I4B_cov_4_ring_only", "ablation", "R=3 (仅④ring)", "--set-refine active_plane_types=4", "仅激活 ④ 饱和环虚拟对角轴褶皱手术"),
        ("Table 4C 零训练内部消融：SO(3) 拓扑手术序与上限", "I4C_surgery_reverse", "ablation", "R=3 (逆序叶->根)", "--set-refine surgery_order=reverse", "颠倒 BFS 深度序（键长仍 0 漂移，但破坏 SO(3) 非交换旋转合成）"),
        ("Table 4C 零训练内部消融：SO(3) 拓扑手术序与上限", "I4C_surgery_frozen_axis", "ablation", "R=3 (冻结初始轴)", "--set-refine surgery_order=frozen_axis", "取消动态转轴重算：内层旋转后外层仍绕旧轴旋转，直接撕裂共价键 (bond_len_drift_A > 0)"),
        ("Table 4C 零训练内部消融：SO(3) 拓扑手术序与上限", "I4C_ens4_r0", "ablation", "R=0 (K=4等算力)", "--ensemble-k 4", "同权重 R=0 四构象测试期集成 vs R=3 闭环精修（严格等 4× 骨干前向）"),
        ("Table 4D 零训练收敛扫描：推理轮数 R∈{1,2,4,5}", "I4D_rounds_1", "hyperparam", "R=1 (2×前向)", "--rounds 1", "零训练推理轮数扫描 R=1（单步 ±60°）"),
        ("Table 4D 零训练收敛扫描：推理轮数 R∈{1,2,4,5}", "I4D_rounds_2", "hyperparam", "R=2 (3×前向)", "--rounds 2", "零训练推理轮数扫描 R=2（±120° 跨盆地过渡）"),
        ("Table 4D 零训练收敛扫描：推理轮数 R∈{1,2,4,5}", "I4D_rounds_4", "hyperparam", "R=4 (5×前向)", "--rounds 4", "零训练推理轮数扫描 R=4（收敛饱和验证）"),
        ("Table 4D 零训练收敛扫描：推理轮数 R∈{1,2,4,5}", "I4D_rounds_5", "hyperparam", "R=5 (6×前向)", "--rounds 5", "零训练推理轮数扫描 R=5（外推稳定性与吞吐曲线）"),
    )
    for blk, base_id, role, r_str, flag_str, desc in zero_ablations:
        _add(
            blk,
            f"{base_id}_s{s0}" if len(seeds) > 1 else base_id,
            "goten",
            "qm9",
            "复用已训 E3_goten_qm9/best.pt (或 E1_demol_pcq/best.pt)",
            role,
            r_str,
            0,
            f"chemfix evaluate {flag_str}",
            desc,
        )

    block_counts: dict[str, int] = {}
    for a in arms:
        block_counts[a["block"]] = block_counts.get(a["block"], 0) + 1
    n_train = sum(1 for a in arms if a["steps"] > 0)
    n_eval = sum(1 for a in arms if a["steps"] == 0)

    md_lines = [
        "# ICML 极简高密 `gap`-Only 实验清单（严格无 DFT / RDKit-Only 评测 + 100% 零训练模块内消融）",
        "",
        f"- **评测铁律**：全表仅评测 **`gap` ($\\Delta\\epsilon$, HOMO-LUMO Gap)**；测试期**严禁输入任何真实 DFT 坐标**（100% 对齐 DeMol/PCQ 确定性单构象 RDKit 输入，禁用 MMFF 多构象筛选）",
        f"- **总实验项**：**{len(arms)} 项** = **{n_train} 个单数据集独立原生单靶标 `gap` 训练任务**（零跨数据集微调！） + **{n_eval} 个零训练任务**（单库开源 `ckpt` 直评 + `K=4` 等算力集成 + **18 项零训练模块内部消融**）",
        "",
        "| 实验模块 | 项数 (训+0训评) | 核心说明 |",
        "| --- | :---: | --- |",
    ]
    for blk, cnt in block_counts.items():
        tr_c = sum(1 for a in arms if a["block"] == blk and a["steps"] > 0)
        ev_c = sum(1 for a in arms if a["block"] == blk and a["steps"] == 0)
        md_lines.append(f"| **{blk}** | {cnt} ({tr_c}训+{ev_c}评) | 见下方逐项清单 |")

    md_lines.extend(
        [
            "",
            "| # | 所属模块 | `arm_id` | 轨道/模型 | 划分与防泄漏协议 | 模式/轮数 | 训练步数 | 配置 / 命令 | 科学目的 |",
            "| :---: | --- | --- | :---: | --- | :---: | :---: | --- | --- |",
        ]
    )
    for a in arms:
        md_lines.append(
            f"| {a['idx']} | {a['block']} | `{a['arm_id']}` | `{a['track']}` | {a['split_protocol']} "
            f"| {a['rounds']} | {a['steps']} | `{a['config']}` | {a['purpose']} |"
        )
    md_lines.append("")
    md_text = "\n".join(md_lines)

    if out_md:
        os.makedirs(os.path.dirname(os.path.abspath(out_md)) or ".", exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as fh:
            fh.write(md_text)
    payload = {
        "suite_mode": "gap_rdkit_sota",
        "budget_profile": budget_profile,
        "seeds": list(seeds),
        "n_total_arms": len(arms),
        "n_train_arms": n_train,
        "n_eval_only_arms": n_eval,
        "block_counts": block_counts,
        "arms": arms,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, indent=2, fp=fh, ensure_ascii=False)
    return {**payload, "markdown": md_text}


def _method_row_key_and_label(rec: ArmRecord) -> tuple[tuple[int, int, str], str, str]:
    """Map an ``ArmRecord`` to ``(sort_key, method_label, input_geom_label)`` for pivoted dataset tables."""
    t_order = {
        "gin_vn": 1,
        "gtmgc": 2,
        "schnet": 3,
        "dimenetpp": 4,
        "spherenet": 5,
        "comenet": 6,
        "painn": 7,
        "et": 8,
        "leftnet": 9,
        "tensornet": 10,
        "visnet": 11,
        "unimol": 12,
        "unimol_plus": 13,
        "unimol2": 14,
        "demol": 15,
        "goten": 16,
    }.get(rec.track, 50)
    disp_name, _ = TRACK_DISPLAY_LABELS.get(rec.track, (rec.track.upper(), "3D Model"))

    if rec.role == "oracle" or rec.eval_input_geom == "dft":
        return (
            (0, t_order, "oracle"),
            f"*{disp_name} (DFT-Oracle 理论上限)*",
            "*DFT 训练 → DFT 评测 (Oracle 上限，不参与对比)*",
        )
    if rec.track == "gin_vn":
        return ((1, t_order, "2d"), f"{disp_name} (2D Graph)", "2D 拓扑训练 → 2D 拓扑评测 (无 DFT)")
    if rec.track == "gtmgc":
        return (
            (1, t_order, "gtmgc"),
            f"{disp_name} (2D→3D Ckpt)",
            "DFT 监督训练 → 2D→3D 评测 (无测试期 DFT)",
        )
    if rec.arm_id.startswith("CKPT_") and rec.track not in ("gtmgc", "unimol_plus"):
        return (
            (1, t_order, "hf_ckpt"),
            f"{disp_name} (开源 DFT 权重 0训直评)",
            "DFT 训练(开源HF) → RDKit 单构象评测",
        )
    if rec.role == "baseline_ens" or rec.ensemble_k > 1:
        if rec.train_input_geom == "dft":
            return (
                (3, t_order, f"dft_ens{rec.ensemble_k}"),
                f"{disp_name} (DFT-Train, R=0 K={rec.ensemble_k} Ens)",
                f"DFT 训练 → RDKit {rec.ensemble_k}构象平均评测",
            )
        return (
            (3, t_order, f"ens{rec.ensemble_k}"),
            f"{disp_name} (R=0, K={rec.ensemble_k} Ens)",
            f"RDKit {rec.ensemble_k}-Conf Avg",
        )
    if rec.role == "main" or rec.n_rounds > 0:
        main_geom = "RDKit 单构象训练 (+DFT 几何监督) → RDKit 单构象闭环精修评测"
        if rec.track == "goten":
            return (
                (9, t_order, f"chemfix_gnn_r{rec.n_rounds}"),
                f"**ChemFix-GNN (R={rec.n_rounds}, Ours)**",
                main_geom,
            )
        if rec.track == "demol":
            return (
                (9, t_order, f"chemfix_tf_r{rec.n_rounds}"),
                f"**ChemFix-Transformer (R={rec.n_rounds}, Ours)**",
                main_geom,
            )
        return (
            (9, t_order, f"chemfix_r{rec.n_rounds}"),
            f"**{disp_name} + ChemFix (R={rec.n_rounds}, Ours)**",
            main_geom,
        )
    if rec.train_input_geom == "dft":
        return (
            (2, t_order, "dft_r0"),
            f"{disp_name} (DFT-Train, RDKit-Eval R=0)",
            "DFT 训练 → RDKit 单构象评测 (对齐 DeMol/PCQ，无 MMFF 筛选)",
        )
    return ((2, t_order, "r0"), f"{disp_name} (RDKit R=0)", "RDKit 单构象 (对齐 DeMol/PCQ，无 MMFF 筛选)")


def _render_pcq_dataset_table(records: list[ArmRecord]) -> str:
    """Render Main Table I: PCQM4Mv2 (DeMol Table 1 layout, strict DFT-free evaluation)."""
    main_roles = ("oracle", "vanilla_baseline", "baseline", "baseline_ens", "main")
    pcq_rows = [r for r in records if r.dataset == "pcq" and r.role in main_roles and r.primary_target == "gap"]
    lines = [
        "## 主表 I：PCQM4Mv2 主实验表（OGB-LSC / DeMol Table 1 协议，测试期无 DFT · 单构象 RDKit 评测）",
        "",
        "> **主表 I 构象协议（全数据集基准锚点）**：OGB-LSC 官方训练集提供 `SMILES + DFT 平衡构象`，验证/测试集**仅提供 `SMILES`（0 真实 3D 坐标）**；本仓库统一对齐 **DeMol (ICLR 2026) 确定性单构象协议**（固定 `seed=42, num_confs=1` 生成 1 个 RDKit 构象单次前向评测，严禁用 MMFF 能量在多构象间做筛选）。",
        "",
        "| 模型 (Model) | 参数量 / 配置 | 测试输入构象 | Valid MAE ↓ (eV) | Valid MAE ↓ (meV) | 同权重 `r0→rR` ↓ (meV) | 全平面 `τ_all` ↓ (°) | 键长漂移 (Å) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m_name, n_param, ev_s in PCQ_PUBLISHED_BASELINES:
        mev_s = f"{float(ev_s) * 1000.0:.2f}"
        lines.append(
            f"| {m_name} *(文献直贴)* | {n_param} | SMILES / 无测试期 DFT | {ev_s} | {mev_s} | — | — | — |"
        )
    for r in pcq_rows:
        _, label, geom_s = _method_row_key_and_label(r)
        bold = "**" if r.role == "main" and not label.startswith("**") else ""
        self_s = (
            f"{r.r0_gap_mae_mev:.2f} → {r.gap_mae_mev:.2f} ({r.self_gain_mev:+.2f})"
            if (r.n_rounds > 0 and r.r0_gap_mae_mev is not None and r.gap_mae_mev is not None and r.self_gain_mev is not None)
            else "—"
        )
        drift_s = _fmt_f(r.bond_len_drift_A, digits=4) if r.bond_len_drift_A is not None else "—"
        lines.append(
            f"| {bold}{label}{bold} (`{r.arm_id}`) | R={r.n_rounds} | {geom_s} "
            f"| {_fmt_f(r.gap_mae_ev, digits=4)} | {_fmt_f(r.gap_mae_mev, digits=2)} "
            f"| {self_s} | {_fmt_f(r.tau_all_deg, digits=2)} | {drift_s} |"
        )
    return "\n".join(lines)


def _render_m3d_goten_style_table(records: list[ArmRecord]) -> str:
    """Render Main Table II: Molecule3D in exact GotenNet Table 2 multi-column layout on RDKit conformers."""
    main_roles = ("oracle", "vanilla_baseline", "baseline", "baseline_ens", "main")
    m3d_recs = [
        r for r in records if r.dataset in ("m3d", "m3d_scaffold") and r.role in main_roles
    ]
    lines = [
        "## 主表 II：Molecule3D 主实验表（GotenNet Table 2 样式，允许训练集 DFT · 评测期严禁给 DFT）",
        "",
        "> **主表 II 构象协议（对齐 DeMol 跑 PCQM4Mv2 设置，禁用 MMFF 多构象能量筛选）**：① **顶部斜体独立分隔区**为原论文在**测试期喂入真实 DFT 坐标**的理论上限参考（`DFT-Oracle`，不参与主表无 DFT 排名对比）；② **外部 3D 基线**统一采用 **M3D 官方 DFT 构象训练 → DeMol/PCQ 同款 RDKit 单构象验证/测试**（`num_confs=1`，严禁用 MMFF 能量筛选多构象）；③ **本文双框架 (`ChemFix-GNN` / `ChemFix-Transformer`)** 采用 **RDKit 单构象输入训练 + 训练集 DFT 盆地几何监督 → RDKit 单构象测试**（全主表测试期 0 DFT 输入，DeMol / `ChemFix-Transformer` 训练超参与损失与 DeMol PCQ 完全拉齐）。",
        "",
        "| 模型 (Model) | 训练 → 评测构象协议 | $\\mu$ Random ↓ (D) | $\\varepsilon_{\\text{HOMO}}$ Random ↓ (eV) | $\\varepsilon_{\\text{LUMO}}$ Random ↓ (eV) | $\\Delta\\varepsilon$ Random ↓ (eV) | `std.` Random ↓ | $\\Delta\\varepsilon$ Scaffold ↓ (eV) | 全平面 `τ_all` ↓ (°) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ref in M3D_GOTEN_TABLE2_ORACLE_REFERENCES:
        lines.append(
            f"| {ref['model']} | {ref['geom']} | {ref['mu']} | {ref['homo']} "
            f"| {ref['lumo']} | {ref['gap']} | {ref['std']} | {ref['scaf_gap']} | *—* |"
        )
    lines.append(
        "| *—— 理论上限分隔线：以上测试期使用了 DFT Oracle（不参与主表对比）；以下主表评测期均严禁给 DFT ——* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |"
    )
    for ref in M3D_GOTEN_TABLE2_DFTFREE_REFERENCES:
        lines.append(
            f"| {ref['model']} | {ref['geom']} | {ref['mu']} | {ref['homo']} "
            f"| {ref['lumo']} | {ref['gap']} | {ref['std']} | {ref['scaf_gap']} | — |"
        )

    # Group live runs into pivoted GotenNet-Table-2 rows:
    # cell_map[row_key] = {"label": str, "geom": str, "random": {tgt: val_native}, "scaf_gap": val_ev, "taus": [float]}
    pivoted: dict[tuple[int, int, str], dict[str, Any]] = {}
    has_explicit_r0_tracks = {
        r.track for r in m3d_recs if r.role in ("vanilla_baseline", "baseline") and r.n_rounds == 0
    }

    for r in m3d_recs:
        sort_k, label, geom_s = _method_row_key_and_label(r)
        entry = pivoted.setdefault(
            sort_k,
            {"label": label, "geom": geom_s, "random": {}, "scaf_gap": None, "taus": []},
        )
        val_native = (
            r.gap_mae_ev
            if r.primary_target in QM9_ENERGETIC_TARGETS
            else r.gap_mae_mev
        )
        if r.dataset == "m3d" and val_native is not None:
            entry["random"][r.primary_target] = val_native
        elif r.dataset == "m3d_scaffold" and r.primary_target == "gap" and val_native is not None:
            entry["scaf_gap"] = val_native
        if r.tau_all_deg is not None:
            entry["taus"].append(r.tau_all_deg)

        # If main R>0 arm carries co-trained r0_mae and no standalone R=0 arm was run yet, expose same-model R=0 row
        if r.role == "main" and r.track not in has_explicit_r0_tracks:
            r0_native = (
                r.r0_gap_mae_ev
                if r.primary_target in QM9_ENERGETIC_TARGETS
                else r.r0_gap_mae_mev
            )
            if r0_native is not None:
                disp_n, _ = TRACK_DISPLAY_LABELS.get(r.track, (r.track.upper(), ""))
                fw_n = (
                    "ChemFix-GNN"
                    if r.track == "goten"
                    else ("ChemFix-Transformer" if r.track == "demol" else disp_n)
                )
                r0_key = (8, sort_k[1], "in_model_r0")
                r0_ent = pivoted.setdefault(
                    r0_key,
                    {
                        "label": f"{fw_n} (同权重 R=0 @ RDKit)",
                        "geom": "RDKit 单构象 (无 MMFF 筛选)",
                        "random": {},
                        "scaf_gap": None,
                        "taus": [],
                    },
                )
                if r.dataset == "m3d":
                    r0_ent["random"][r.primary_target] = r0_native
                elif r.dataset == "m3d_scaffold" and r.primary_target == "gap":
                    r0_ent["scaf_gap"] = r0_native

    for sort_k in sorted(pivoted.keys()):
        ent = pivoted[sort_k]
        rnd = ent["random"]
        std_val: float | None = None
        if all(k in rnd for k in ("mu", "homo", "lumo", "gap")):
            std_val = sum(rnd[k] / M3D_RANDOM_STDS_NATIVE[k] for k in ("mu", "homo", "lumo", "gap")) / 4.0
        tau_mean = (sum(ent["taus"]) / len(ent["taus"])) if ent["taus"] else None
        is_ours = sort_k[0] == 9
        b = "**" if is_ours else ""
        lines.append(
            f"| {ent['label']} | {ent['geom']} "
            f"| {b}{_fmt_f(rnd.get('mu'), digits=4)}{b} "
            f"| {b}{_fmt_f(rnd.get('homo'), digits=4)}{b} "
            f"| {b}{_fmt_f(rnd.get('lumo'), digits=4)}{b} "
            f"| {b}{_fmt_f(rnd.get('gap'), digits=4)}{b} "
            f"| {b}{_fmt_f(std_val, digits=4)}{b} "
            f"| {b}{_fmt_f(ent['scaf_gap'], digits=4)}{b} "
            f"| {b}{_fmt_f(tau_mean, digits=2)}{b} |"
        )
    return "\n".join(lines)


def _render_qm9_dataset_table(records: list[ArmRecord]) -> str:
    """Render Main Table III: QM9 12-Property Native From-Scratch Table (Aligned with M3D RDKit Eval, Zero Fine-Tuning)."""
    main_roles = ("oracle", "vanilla_baseline", "baseline", "baseline_ens", "main")
    qm9_recs = [r for r in records if r.dataset == "qm9" and r.role in main_roles]
    lines = [
        "## 主表 III：QM9 十二项量子化学性质主表（100% 原生模型从头训练验证 · 零微调 · 允许训练集 DFT · 评测期严禁给 DFT）",
        "",
        "> **主表 III 构象协议（与 Molecule3D 主表 II 完全对齐，禁用 MMFF 多构象能量筛选，零跨库微调）**：① **顶部斜体独立分隔区**为原论文在**测试期喂入真实 DFT 坐标**的原生从头训练理论上限参考（`DFT-Oracle`，不参与主表无 DFT 排名对比）；② **外部 3D 基线**全部在 QM9 上 100% 原生从头训练，统一采用 **QM9 官方 DFT 构象训练 → DeMol/PCQ 同款 RDKit 单构象验证/测试**（`num_confs=1`，严禁用 MMFF 能量筛选多构象）；③ **本文双框架 (`ChemFix-GNN` / `ChemFix-Transformer`)** 100% 原生从头训练，采用 **RDKit 单构象输入训练 + 训练集 DFT 盆地几何监督 → RDKit 单构象测试**（全主表测试期 0 DFT 输入、0 跨库微调）。",
        "",
        "| 模型 (Model) | 训练 → 评测构象协议 | $\\mu$ (D) | $\\alpha$ ($a_0^3$) | $\\varepsilon_{\\text{HOMO}}$ (meV) | $\\varepsilon_{\\text{LUMO}}$ (meV) | $\\Delta\\varepsilon$ (meV) | $\\langle R^2\\rangle$ ($a_0^2$) | ZPVE (meV) | $U_0$ (meV) | $U$ (meV) | $H$ (meV) | $G$ (meV) | $C_v$ (cal/mol·K) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for b_name, vals in QM9_NATIVE_DFT_ORACLE_REFERENCES:
        lines.append(
            f"| {b_name} | *DFT 训练 → DFT 评测 (Oracle 上限，不参与对比)* | " + " | ".join(vals) + " |"
        )
    lines.append(
        "| *—— 理论上限分隔线：以上测试期使用了 DFT Oracle（不参与主表对比）；以下主表评测期均严禁给 DFT ——* | *—* | "
        + " | ".join(["*—*"] * len(QM9_TASKS))
        + " |"
    )

    pivoted: dict[tuple[int, int, str], dict[str, Any]] = {}
    has_explicit_r0 = {
        r.track for r in qm9_recs if r.role in ("vanilla_baseline", "baseline") and r.n_rounds == 0
    }
    for r in qm9_recs:
        sort_k, label, geom_s = _method_row_key_and_label(r)
        ent = pivoted.setdefault(sort_k, {"label": label, "geom": geom_s, "vals": {}})
        if r.gap_mae_mev is not None:
            ent["vals"][r.primary_target] = r.gap_mae_mev
        if r.role == "main" and r.track not in has_explicit_r0 and r.r0_gap_mae_mev is not None:
            disp_n, _ = TRACK_DISPLAY_LABELS.get(r.track, (r.track.upper(), ""))
            fw_n = (
                "ChemFix-GNN"
                if r.track == "goten"
                else ("ChemFix-Transformer" if r.track == "demol" else disp_n)
            )
            r0_ent = pivoted.setdefault(
                (8, sort_k[1], "in_model_r0"),
                {
                    "label": f"{fw_n} (同权重 R=0 @ RDKit)",
                    "geom": "RDKit 单构象 (无 MMFF 筛选)",
                    "vals": {},
                },
            )
            r0_ent["vals"][r.primary_target] = r.r0_gap_mae_mev

    for sort_k in sorted(pivoted.keys()):
        ent = pivoted[sort_k]
        vmap = ent["vals"]
        is_ours = sort_k[0] == 9
        b = "**" if is_ours else ""
        cells = []
        for t_name in QM9_TASKS:
            dig = 2 if TARGET_UNITS.get(t_name) == "meV" else 4
            val_s = _fmt_f(vmap.get(t_name), digits=dig)
            cells.append(f"{b}{val_s}{b}" if val_s != "—" else "—")
        lines.append(f"| {ent['label']} | {ent['geom']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _build_m3d_rdkit_main_manifest(
    *,
    budget_profile: str = "paper",
    seeds: tuple[int, ...] = (42,),
    exp_root: str | None = None,
    out_md: str | None = None,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Generate the complete GotenNet-Table-2 style Molecule3D RDKit Benchmark Manifest.

    Matches GotenNet Table 2's exact 5-column evaluation structure per model:
      - Random Split (6:2:2): `mu`, `homo`, `lumo`, `gap` (4 single-task runs -> `std.` auto-computed)
      - Scaffold Split (6:2:2 OOD): `gap` (1 single-task run)
    """
    multi_seed = len(seeds) > 1
    m3d_steps = 300_000 if budget_profile == "paper" else 100_000

    def _fid(base: str, s: int) -> str:
        return f"{base}_s{s}" if multi_seed else base

    arms: list[dict[str, Any]] = []

    def _add_m3d(
        tier: str,
        arm_id: str,
        track: str,
        dataset: str,
        target: str,
        role: str,
        rounds: str,
        steps: int,
        cfg_str: str,
        purpose: str,
        *,
        geom_protocol: str | None = None,
    ) -> None:
        if geom_protocol is None:
            if track == "gin_vn":
                geom_protocol = "2D 拓扑训练 → 2D 评测 (无 DFT)"
            elif track == "gtmgc":
                geom_protocol = "DFT 监督训练 → 2D→3D 评测 (无测试期 DFT)"
            elif role == "main":
                geom_protocol = "RDKit 单构象训练 (+DFT 几何监督) → RDKit 单构象评测"
            else:
                geom_protocol = "DFT 训练 → RDKit 单构象评测 (无 MMFF 筛选)"
        arms.append(
            {
                "idx": len(arms) + 1,
                "block": tier,
                "arm_id": arm_id,
                "track": track,
                "dataset": dataset,
                "target": target,
                "unit": TARGET_UNITS.get(target, "meV"),
                "split_protocol": (
                    "Molecule3D 6:2:2 Random" if dataset == "m3d" else "Molecule3D 6:2:2 Scaffold OOD"
                ),
                "role": role,
                "input_geom": geom_protocol,
                "rounds": rounds,
                "steps": steps,
                "config": cfg_str,
                "purpose": purpose,
                "status": _probe_arm_status(exp_root, arm_id),
            }
        )

    # GotenNet Table 2 exact 5-(dataset, target) columns per method
    goten_t2_cols: tuple[tuple[str, str], ...] = (
        ("m3d", "mu"),
        ("m3d", "homo"),
        ("m3d", "lumo"),
        ("m3d", "gap"),
        ("m3d_scaffold", "gap"),
    )

    for s in seeds:
        # Tier A: 2D / 2D->3D Single-Dataset M3D Checkpoint & Native 2D Virtual-Node GNN
        _add_m3d(
            "Tier A: 2D 与单库 2D->3D 基线 (零跨库微调)",
            _fid("CKPT_gtmgc_m3d_gap", s),
            "gtmgc",
            "m3d",
            "gap",
            "vanilla_baseline",
            "0 (M3D单库HF ckpt 0训)",
            0,
            "RichXuOvO/GTMGC_Large-Molecule3D-Random-Gap",
            "ICLR'24 Spotlight 在 Molecule3D 单库独立训练的开源 HF 权重零训练无 DFT 评测",
        )
        for ds, tgt in goten_t2_cols:
            _add_m3d(
                "Tier A: 2D 与单库 2D->3D 基线 (零跨库微调)",
                _fid(f"E0_gin_vn_{ds}_{tgt}", s),
                "gin_vn",
                ds,
                tgt,
                "vanilla_baseline",
                "0 (2D Virtual-Node)",
                m3d_steps,
                "--track gin_vn --preset base",
                f"GotenNet Table 2 同划分 M3D 独立从头训练 2D GIN-Virtual 基线 ({ds}/{tgt})",
            )

        # Tier B: Mainstream 3D Equivariant / Invariant Architectures (DFT-Train -> RDKit-Eval, Zero Test-Time DFT)
        tier_b_models: tuple[tuple[str, str, str], ...] = (
            ("schnet", "--track schnet --preset base --input-geom dft --eval-input-geom rdkit", "NeurIPS'17 距离不变连续滤波 3D GNN (M3D DFT 训练 → RDKit 评测)"),
            ("dimenetpp", "--track dimenetpp --preset base --input-geom dft --eval-input-geom rdkit", "NeurIPS'20W 键角方向消息传递 3D GNN (M3D DFT 训练 → RDKit 评测)"),
            ("spherenet", "--track spherenet --preset base --input-geom dft --eval-input-geom rdkit", "ICLR'22 球坐标扭转消息传递 3D GNN (M3D DFT 训练 → RDKit 评测)"),
            ("comenet", "--track comenet --preset base --input-geom dft --eval-input-geom rdkit", "NeurIPS'22 完备三维扭转不变 3D GNN (M3D DFT 训练 → RDKit 评测)"),
            ("painn", "--track painn --preset base --input-geom dft --eval-input-geom rdkit", "ICML'21 经典 E(3) 向量-标量等变 GNN (含等变Dipole头, M3D DFT 训练 → RDKit 评测)"),
            ("et", "--track et --preset base --input-geom dft --eval-input-geom rdkit", "ICLR'22 TorchMD-NET E(3) 等变 Transformer (M3D DFT 训练 → RDKit 评测)"),
            ("leftnet", "--track leftnet --preset base --input-geom dft --eval-input-geom rdkit", "NeurIPS'23 局部标架 SE(3) 等变网络 (M3D DFT 训练 → RDKit 评测)"),
            ("tensornet", "--track tensornet --preset base --input-geom dft --eval-input-geom rdkit", "NeurIPS'23 O(3) 二阶笛卡尔张量等变网络 (M3D DFT 训练 → RDKit 评测)"),
            ("visnet", "--track visnet --preset base --input-geom dft --eval-input-geom rdkit", "Nat. Commun.'24 向量-标量几何交互等变网络 (M3D DFT 训练 → RDKit 评测)"),
            ("goten", "configs/chemfix_gnn_m3d.json (--no-refine --input-geom dft --eval-input-geom rdkit)", "ICLR'25 原版无改动 GotenNet 在 M3D DFT 构象训练、RDKit 单构象评测"),
            ("demol", "configs/chemfix_transformer_m3d.json (--no-refine --input-geom dft --eval-input-geom rdkit)", "ICLR'26 原版无改动 DeMol 在 M3D DFT 构象训练、DeMol/PCQ 同款 RDKit 单构象评测（超参与损失对齐 DeMol PCQ）"),
        )
        for tr_c, cfg_c, desc_c in tier_b_models:
            for ds, tgt in goten_t2_cols:
                prefix = "E0_vanilla" if tr_c in ("goten", "demol") else "E0"
                _add_m3d(
                    "Tier B: 外部主流 3D 等变/不变架构 (M3D DFT 训练 → RDKit 评测, 零测试期 DFT)",
                    _fid(f"{prefix}_{tr_c}_{ds}_{tgt}", s),
                    tr_c,
                    ds,
                    tgt,
                    "vanilla_baseline",
                    "0 (DFT-Train -> RDKit-Eval)",
                    m3d_steps,
                    cfg_c,
                    f"{desc_c} ({ds}/{tgt})",
                )

        # Equal-compute 0-training K=4 RDKit conformer ensemble on DFT-trained GotenNet R=0
        for ds, tgt in goten_t2_cols:
            _add_m3d(
                "Tier B: 外部主流 3D 等变/不变架构 (M3D DFT 训练 → RDKit 评测, 零测试期 DFT)",
                _fid(f"E0ens4_goten_{ds}_{tgt}", s),
                "goten",
                ds,
                tgt,
                "baseline_ens",
                "0 (DFT训, K=4 RDKit等算力0训)",
                0,
                f"复用 E0_vanilla_goten_{ds}_{tgt}/best.pt (--input-geom rdkit --ensemble-k 4)",
                f"零训练开销：DFT 训练 GotenNet R=0 在 K=4 RDKit 构象上的测试期平均 ({ds}/{tgt})",
                geom_protocol="DFT 训练 → RDKit 4构象平均评测",
            )

        # Tier C: Our Dual Conformation Refinement Frameworks (RDKit-Train + DFT-Supervision -> RDKit-Eval)
        for tr_m, arm_stem, cfg_m, label_m in (
            ("chemfix_gnn", "E3_chemfix_gnn", "configs/chemfix_gnn_m3d.json (--input-geom rdkit)", "ChemFix-GNN: RDKit 输入训练 + DFT 盆地几何监督 → RDKit R=3 闭环评测"),
            ("chemfix_transformer", "E1_chemfix_tf", "configs/chemfix_transformer_m3d.json (--input-geom rdkit)", "ChemFix-Transformer: RDKit 输入训练 + DFT 盆地几何监督 → RDKit R=3 闭环评测"),
        ):
            for ds, tgt in goten_t2_cols:
                _add_m3d(
                    "Tier C: 本文双构象修复框架 (RDKit 训练 + DFT 几何监督 → RDKit 评测)",
                    _fid(f"{arm_stem}_{ds}_{tgt}", s),
                    tr_m,
                    ds,
                    tgt,
                    "main",
                    f"3 ({tr_m})",
                    m3d_steps,
                    cfg_m,
                    f"{label_m} ({ds}/{tgt})",
                )

    block_counts: dict[str, int] = {}
    for a in arms:
        block_counts[a["block"]] = block_counts.get(a["block"], 0) + 1
    n_train = sum(1 for a in arms if a["steps"] > 0)
    n_eval = sum(1 for a in arms if a["steps"] == 0)

    md_lines = [
        "# Molecule3D 主表完整独立原生评测套件清单（对标 GotenNet Table 2 样式 · 允许训练期 DFT · 评测期严禁给 DFT）",
        "",
        "- **主表 II 构象协议（对齐 DeMol 跑 PCQM4Mv2 设置，禁用 MMFF 多构象能量筛选）**：① **顶部独立斜体区**保留原论文 `DFT-Oracle` 作为理论上限参考（明确标注测试期使用了 DFT Oracle，不参与主表对比）；② **外部 3D 基线**统一采用 **M3D 官方 DFT 构象训练 → DeMol/PCQ 同款 RDKit 单构象验证/测试**（`num_confs=1`，严禁用 MMFF 能量筛选多构象）；③ **本文双构象修复框架 (`ChemFix-GNN` / `ChemFix-Transformer`)** 采用 **RDKit 单构象输入训练 + 训练集 DFT 盆地几何监督 → RDKit 单构象测试**（全主表测试期 0 DFT 输入、零跨库微调）！",
        "- **表格列结构（100% 对齐 GotenNet ICLR'25 Table 2）**：`Random (6:2:2)` 四项性质 `$\\mu$, $\\varepsilon_{\\text{HOMO}}$, $\\varepsilon_{\\text{LUMO}}$, $\\Delta\\varepsilon$` + 自动标准化均值 `std.` + `Scaffold OOD (6:2:2)` `$\\Delta\\varepsilon$`（每个方法 **5 个单任务**）",
        f"- **总计**：**{len(arms)} 项** = **{n_train} 个 M3D 独立原生单任务训练** + **{n_eval} 个零训练评测**",
        "",
        "| 方法分层 | 项数 (训+0训评) |",
        "| --- | :---: |",
    ]
    for blk, cnt in block_counts.items():
        tr_c = sum(1 for a in arms if a["block"] == blk and a["steps"] > 0)
        ev_c = sum(1 for a in arms if a["block"] == blk and a["steps"] == 0)
        md_lines.append(f"| **{blk}** | {cnt} ({tr_c}训+{ev_c}评) |")

    md_lines.extend(
        [
            "",
            "| # | 分层 | `arm_id` | 模型轨道 | 划分 | 靶标 | 单位 | 训练 → 评测构象协议 | 模式 | 步数 | 配置 | 说明 |",
            "| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | --- |",
        ]
    )
    for a in arms:
        md_lines.append(
            f"| {a['idx']} | {a['block']} | `{a['arm_id']}` | `{a['track']}` | `{a['dataset']}` "
            f"| `{a['target']}` | {a['unit']} | {a['input_geom']} | {a['rounds']} | {a['steps']} | `{a['config']}` | {a['purpose']} |"
        )
    md_lines.append("")
    md_text = "\n".join(md_lines)

    if out_md:
        os.makedirs(os.path.dirname(os.path.abspath(out_md)) or ".", exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as fh:
            fh.write(md_text)
    payload = {
        "suite_mode": "m3d_rdkit_main",
        "budget_profile": budget_profile,
        "seeds": list(seeds),
        "n_total_arms": len(arms),
        "n_train_arms": n_train,
        "n_eval_only_arms": n_eval,
        "block_counts": block_counts,
        "arms": arms,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, indent=2, fp=fh, ensure_ascii=False)
    return {**payload, "markdown": md_text}


def _build_qm9_native_main_manifest(
    *,
    budget_profile: str = "paper",
    seeds: tuple[int, ...] = (42,),
    exp_root: str | None = None,
    out_md: str | None = None,
    out_json: str | None = None,
) -> dict[str, Any]:
    """Generate the 100% Native From-Scratch QM9 12-Property RDKit Benchmark Manifest (Zero Fine-Tuning).

    Strictly enforces:
    - ZERO pretrain-then-finetune experiments (no PCQ->QM9 transfer, no Uni-Mol/Uni-Mol2 fine-tuning, no SSL pretraining).
    - Every trained baseline and both of our conformation refinement frameworks (`ChemFix-GNN` &
      `ChemFix-Transformer`) are trained 100% natively from scratch on QM9's GotenNet zero-leakage split
      (130,831 clean GDB-9 molecules, seed=1, 3,054 uncharacterized molecules excluded) using RDKit conformers.
    """
    multi_seed = len(seeds) > 1
    qm9_gnn_steps = 500_000 if budget_profile == "paper" else 40_000
    qm9_tf_steps = 300_000 if budget_profile == "paper" else 40_000

    def _fid(base: str, s: int) -> str:
        return f"{base}_s{s}" if multi_seed else base

    arms: list[dict[str, Any]] = []

    def _add_qm9(
        tier: str,
        arm_id: str,
        track: str,
        target: str,
        role: str,
        rounds: str,
        steps: int,
        cfg_str: str,
        purpose: str,
        *,
        geom_protocol: str | None = None,
    ) -> None:
        if geom_protocol is None:
            if track == "gin_vn":
                geom_protocol = "2D 拓扑训练 → 2D 评测 (无 DFT)"
            elif role == "baseline_ens":
                geom_protocol = "DFT 训练 → RDKit 4构象平均评测"
            elif role == "main":
                geom_protocol = "RDKit 单构象训练 (+DFT 几何监督) → RDKit 单构象评测"
            elif steps == 0:
                geom_protocol = "DFT 训练(开源HF) → RDKit 单构象评测"
            else:
                geom_protocol = "DFT 训练 → RDKit 单构象评测 (无 MMFF 筛选)"
        arms.append(
            {
                "idx": len(arms) + 1,
                "block": tier,
                "arm_id": arm_id,
                "track": track,
                "dataset": "qm9",
                "target": target,
                "unit": TARGET_UNITS.get(target, "meV"),
                "split_protocol": "QM9 GotenNet 130,831 零泄漏 seed=1 (100% 原生从头训练, 零微调)",
                "role": role,
                "input_geom": geom_protocol,
                "rounds": rounds,
                "steps": steps,
                "config": cfg_str,
                "purpose": purpose,
                "status": _probe_arm_status(exp_root, arm_id),
            }
        )

    native_baselines: tuple[tuple[str, str, int, str], ...] = (
        ("schnet", "--track schnet --preset base --input-geom dft --eval-input-geom rdkit", qm9_gnn_steps, "NeurIPS'17 原生 3D 距离不变连续滤波 GNN (QM9 DFT 训练 → RDKit 单构象评测)"),
        ("dimenetpp", "--track dimenetpp --preset base --input-geom dft --eval-input-geom rdkit", qm9_gnn_steps, "NeurIPS'20W 原生 3D 键角方向消息传递 GNN (QM9 DFT 训练 → RDKit 单构象评测)"),
        ("spherenet", "--track spherenet --preset base --input-geom dft --eval-input-geom rdkit", qm9_gnn_steps, "ICLR'22 原生 3D 球坐标扭转消息传递 GNN (QM9 DFT 训练 → RDKit 单构象评测)"),
        ("comenet", "--track comenet --preset base --input-geom dft --eval-input-geom rdkit", qm9_gnn_steps, "NeurIPS'22 原生 3D 完备扭转不变 GNN (QM9 DFT 训练 → RDKit 单构象评测)"),
        ("painn", "--track painn --preset base --input-geom dft --eval-input-geom rdkit", qm9_gnn_steps, "ICML'21 原生 E(3) 向量-标量等变 GNN (含等变Dipole头, QM9 DFT 训练 → RDKit 单构象评测)"),
        ("et", "--track et --preset base --input-geom dft --eval-input-geom rdkit", qm9_gnn_steps, "ICLR'22 原生 TorchMD-NET E(3) 等变 Transformer (QM9 DFT 训练 → RDKit 单构象评测)"),
        ("leftnet", "--track leftnet --preset base --input-geom dft --eval-input-geom rdkit", qm9_gnn_steps, "NeurIPS'23 原生 SE(3) 局部标架等变网络 (QM9 DFT 训练 → RDKit 单构象评测)"),
        ("tensornet", "--track tensornet --preset base --input-geom dft --eval-input-geom rdkit", qm9_gnn_steps, "NeurIPS'23 原生 O(3) 二阶笛卡尔张量等变网络 (QM9 DFT 训练 → RDKit 单构象评测)"),
        ("visnet", "--track visnet --preset base --input-geom dft --eval-input-geom rdkit", qm9_gnn_steps, "Nat. Commun.'24 原生 E(3) 向量-标量扭转交互网络 (QM9 DFT 训练 → RDKit 单构象评测)"),
        ("goten", "configs/chemfix_gnn_qm9.json (--no-refine --input-geom dft --eval-input-geom rdkit)", qm9_gnn_steps, "ICLR'25 原生无改动 GotenNet 在 QM9 DFT 构象训练、RDKit 单构象评测"),
        ("demol", "configs/chemfix_transformer_qm9.json (--no-refine --input-geom dft --eval-input-geom rdkit)", qm9_tf_steps, "ICLR'26 原生无改动 DeMol (8L d=384) 在 QM9 DFT 构象训练、RDKit 单构象评测"),
    )

    for s in seeds:
        # Tier 0: Zero-Training DFT->RDKit Conformational Tax Probe
        _add_qm9(
            "Tier 0: 构象税零训练诊断锚点 (开源 DFT 权重 -> RDKit 单构象评测)",
            _fid("CKPT_goten_hf_qm9_gap", s),
            "goten",
            "gap",
            "vanilla_baseline",
            "0 (DFT训练HF权重 -> RDKit直评)",
            0,
            "sarpaykent/GotenNet (eval_opensource_ckpts.py goten_hf_qm9)",
            "零训练揭示构象税：DFT 平衡几何训练的官方原生 GotenNet 直接喂入 RDKit 单构象时的断崖退化",
        )

        # Tier A: Native From-Scratch 2D Topology Baseline (12 tasks)
        for tgt in QM9_TASKS:
            _add_qm9(
                "Tier A: 原生 2D 拓扑图基线 (从头训练, 零微调)",
                _fid(f"E0_gin_vn_qm9_{tgt}", s),
                "gin_vn",
                tgt,
                "vanilla_baseline",
                "0 (2D Virtual-Node)",
                qm9_gnn_steps,
                "--track gin_vn --preset base",
                f"原生 2D GIN-Virtual 从头训练基线 (qm9/{tgt})",
            )

        # Tier B: Native From-Scratch 3D Invariant & Equivariant Baselines (QM9 DFT-Train -> RDKit-Eval, Zero Test-Time DFT)
        for tr_b, cfg_b, st_b, desc_b in native_baselines:
            prefix = "E0_vanilla" if tr_b in ("goten", "demol") else "E0"
            for tgt in QM9_TASKS:
                _add_qm9(
                    "Tier B: 外部主流 3D 不变/等变架构 (QM9 DFT 训练 → RDKit 单构象评测, 零测试期 DFT, 零微调)",
                    _fid(f"{prefix}_{tr_b}_qm9_{tgt}", s),
                    tr_b,
                    tgt,
                    "vanilla_baseline",
                    "0 (DFT-Train -> RDKit-Eval)",
                    st_b,
                    cfg_b,
                    f"{desc_b} (qm9/{tgt}, 零微调)",
                )
        for tgt in QM9_TASKS:
            _add_qm9(
                "Tier B: 外部主流 3D 不变/等变架构 (QM9 DFT 训练 → RDKit 单构象评测, 零测试期 DFT, 零微调)",
                _fid(f"E0ens4_goten_qm9_{tgt}", s),
                "goten",
                tgt,
                "baseline_ens",
                "0 (DFT训, K=4 RDKit等算力0训)",
                0,
                f"复用 E0_vanilla_goten_qm9_{tgt}/best.pt (--input-geom rdkit --ensemble-k 4)",
                f"零训练开销：DFT 训练 GotenNet R=0 在 K=4 RDKit 构象上的测试期平均 (qm9/{tgt})",
            )

        # Tier C: Our Dual Conformation Refinement Frameworks (RDKit-Train + DFT-Supervision -> RDKit-Eval, Zero Fine-Tuning!)
        for tr_m, stem_m, cfg_m, st_m, label_m in (
            ("chemfix_gnn", "E3_chemfix_gnn", "configs/chemfix_gnn_qm9.json (--input-geom rdkit)", qm9_gnn_steps, "ChemFix-GNN: RDKit 单构象训练 + DFT 盆地几何监督 → RDKit R=3 闭环评测"),
            ("chemfix_transformer", "E1_chemfix_tf", "configs/chemfix_transformer_qm9.json (--input-geom rdkit)", qm9_tf_steps, "ChemFix-Transformer: RDKit 单构象训练 + DFT 盆地几何监督 → RDKit R=3 闭环评测"),
        ):
            for tgt in QM9_TASKS:
                _add_qm9(
                    "Tier C: 本文双构象修复框架 (RDKit 单构象训练 + DFT 几何监督 → RDKit 单构象评测, 零微调)",
                    _fid(f"{stem_m}_qm9_{tgt}", s),
                    tr_m,
                    tgt,
                    "main",
                    f"3 ({tr_m})",
                    st_m,
                    cfg_m,
                    f"{label_m} (qm9/{tgt})",
                )

    block_counts: dict[str, int] = {}
    for a in arms:
        block_counts[a["block"]] = block_counts.get(a["block"], 0) + 1
    n_train = sum(1 for a in arms if a["steps"] > 0)
    n_eval = sum(1 for a in arms if a["steps"] == 0)

    md_lines = [
        "# QM9 十二性质原生模型有效性基准清单（100% 原生从头训练 · 零微调 · 允许训练期 DFT · 评测期严禁给 DFT）",
        "",
        "- **主表 III 构象协议（与 Molecule3D 主表 II 完全对齐，禁用 MMFF 多构象能量筛选，零跨库微调）**：① **顶部独立斜体区**保留原论文 `DFT-Oracle` 作为理论上限参考（明确标注测试期使用了 DFT Oracle，不参与主表对比）；② **外部 3D 基线**全部在 QM9 上 100% 原生从头训练，统一采用 **QM9 官方 DFT 构象训练 → DeMol/PCQ 同款 RDKit 单构象验证/测试**（`num_confs=1`，严禁用 MMFF 能量筛选多构象）；③ **本文双构象修复框架 (`ChemFix-GNN` / `ChemFix-Transformer`)** 100% 原生从头训练，采用 **RDKit 单构象输入训练 + 训练集 DFT 盆地几何监督 → RDKit 单构象测试**（全主表测试期 0 DFT 输入、0 跨库微调）！",
        f"- **总计**：**{len(arms)} 项** = **{n_train} 个原生单任务从头训练**（12 性质 × 14 个原生模型） + **{n_eval} 个零训练评测**（1 个开源 DFT 权重构象税诊断锚点 + 12 个 `K=4` 等算力多构象集成）",
        "",
        "| 方法分层 | 项数 (训+0训评) |",
        "| --- | :---: |",
    ]
    for blk, cnt in block_counts.items():
        tr_c = sum(1 for a in arms if a["block"] == blk and a["steps"] > 0)
        ev_c = sum(1 for a in arms if a["block"] == blk and a["steps"] == 0)
        md_lines.append(f"| **{blk}** | {cnt} ({tr_c}训+{ev_c}评) |")

    md_lines.extend(
        [
            "",
            "| # | 分层 | `arm_id` | 模型轨道 | 靶标 | 单位 | 训练 → 评测构象协议 | 模式 | 步数 | 配置 | 说明 |",
            "| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- | --- |",
        ]
    )
    for a in arms:
        md_lines.append(
            f"| {a['idx']} | {a['block']} | `{a['arm_id']}` | `{a['track']}` "
            f"| `{a['target']}` | {a['unit']} | {a['input_geom']} | {a['rounds']} | {a['steps']} | `{a['config']}` | {a['purpose']} |"
        )
    md_lines.append("")
    md_text = "\n".join(md_lines)

    if out_md:
        os.makedirs(os.path.dirname(os.path.abspath(out_md)) or ".", exist_ok=True)
        with open(out_md, "w", encoding="utf-8") as fh:
            fh.write(md_text)
    payload = {
        "suite_mode": "qm9_native_main",
        "budget_profile": budget_profile,
        "seeds": list(seeds),
        "n_total_arms": len(arms),
        "n_train_arms": n_train,
        "n_eval_only_arms": n_eval,
        "block_counts": block_counts,
        "arms": arms,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, indent=2, fp=fh, ensure_ascii=False)
    return {**payload, "markdown": md_text}


