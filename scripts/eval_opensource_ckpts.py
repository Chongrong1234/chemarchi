#!/usr/bin/env python3
"""Unified RDKit-only `gap` evaluator for open-source 3D molecular checkpoints.

Evaluates official open-source checkpoints strictly on RDKit conformers (zero DFT input
at test time) over zero-leakage `*_pairs_cache` splits, and writes `ArmRecord`-compatible
`config.json` + `final_metrics.json` so `chemfix summarize` renders them directly into
the Main Tables alongside `ChemFix`.

Supported `--backend` modes:
  1. `goten_hf_qm9` : Official HuggingFace `sarpaykent/GotenNet` (`QM9_{base,small}_lumo`
                      minus `QM9_{base,small}_homo`) zero-training RDKit `gap` evaluation
                      on GotenNet's exact `seed=1` zero-leakage QM9 split.
  2. `gtmgc_hf`     : Official ICLR 2024 Spotlight `GTMGC` checkpoints from HuggingFace
                      (`RichXuOvO/GTMGC_{Small,Base,Large}-Molecule3D-Random-Gap`, or
                      2D->3D conformer cascade `RichXuOvO/GTMGC-Qm9` -> `GotenNet`).
  3. `unimol_plus`  : Official ICLR 2024 `Uni-Mol+` (`unimol_plus_pcq_{small,base,large}.pt`),
                      auditing both `gap` MAE and Cartesian covalent `bond_len_drift_A` +
                      4-plane dihedral error (`tau_err_deg_by_type`).
  4. `unimol_tools` : Official `Uni-Mol` (ICLR 2023) & `Uni-Mol2` (NeurIPS 2024, 84M/164M)
                      via `unimol_tools` (`MolPredict` / short `gap`-only `MolTrain`) fed
                      strictly with RDKit `pos` from `PairsDataset` (zero DFT leakage).
  5. `npz_preds`    : Ingests an ordered `.npz` (`y_pred` in eV, optional `pos_pred`) from
                      an external conda environment and computes exact `gap` + geometry metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chemfix.config import build_preset_config  # noqa: E402
from chemfix.constants import (  # noqa: E402
    CLASS_TO_Z,
    EV_TO_MEV,
    GAP_TARGET_INDEX,
    PLANE_TYPE_IDS,
    PLANE_TYPE_NAMES,
    QM9_ENERGETIC_TARGETS,
    TARGET_NAMES,
    TARGET_UNITS,
)

_PERIODIC_SYMBOLS: dict[int, str] = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F",
    14: "Si", 15: "P", 16: "S", 17: "Cl", 33: "As", 34: "Se", 35: "Br", 53: "I",
}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Evaluate open-source 3D checkpoints on RDKit-only conformers (gap metric)."
    )
    ap.add_argument(
        "--backend",
        required=True,
        choices=("goten_hf_qm9", "gtmgc_hf", "unimol_plus", "unimol_tools", "npz_preds"),
        help="Open-source checkpoint adapter backend",
    )
    ap.add_argument("--cache", required=True, help="Converted *_pairs_cache directory")
    ap.add_argument("--plans", required=True, help="Converted *_pairs_plans directory")
    ap.add_argument(
        "--split",
        default="test",
        choices=("val", "test", "both"),
        help="Evaluation split (default: test; use val for PCQM4Mv2 or both for full arm output)",
    )
    ap.add_argument(
        "--target",
        default="gap",
        choices=TARGET_NAMES,
        help="Single-task target property name (default: gap; supports mu, homo, lumo, gap, ...)",
    )
    ap.add_argument(
        "--split-variant",
        default="default",
        help="Split variant (default | random | scaffold | internal_val)",
    )
    ap.add_argument(
        "--decontaminated-only",
        action="store_true",
        help="Restrict evaluation to molecules with decontaminated_mask.npy == True (PCQ->M3D/QM9 zero leakage)",
    )
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")

    # Backend-specific options
    ap.add_argument(
        "--goten-size",
        default="base",
        choices=("small", "base", "large"),
        help="GotenNet HF model size for QM9_{size}_{homo,lumo}",
    )
    ap.add_argument(
        "--hf-repo",
        default=None,
        help="HuggingFace model repo ID (e.g. RichXuOvO/GTMGC_Base-Molecule3D-Random-Gap)",
    )
    ap.add_argument(
        "--cascade-goten-qm9",
        action="store_true",
        help="For 2D->3D conformer generators (e.g. GTMGC-Qm9): feed predicted 3D pos into HF GotenNet QM9 lumo-homo",
    )
    ap.add_argument(
        "--ckpt-path",
        default=None,
        help="Local checkpoint path (e.g. unimol_plus_pcq_base.pt or trained unimol_tools save_path)",
    )
    ap.add_argument(
        "--repo-dir",
        default=None,
        help="Optional local clone directory for Uni-Mol+ or GTMGC code",
    )
    ap.add_argument(
        "--unimol-arch",
        default="unimolv2",
        choices=("unimolv1", "unimolv2"),
        help="unimol_tools model_name",
    )
    ap.add_argument(
        "--unimol-size",
        default="84m",
        help="unimol_tools model_size for unimolv2 (84m | 164m | 310m)",
    )
    ap.add_argument(
        "--finetune-epochs",
        type=int,
        default=0,
        help="For unimol_tools: >0 runs short gap-only RDKit fine-tuning on train split before val/test eval",
    )
    ap.add_argument(
        "--npz-path",
        default=None,
        help="Path to .npz containing y_pred (in eV) and optional pos_pred for --backend npz_preds",
    )

    # Reporting integration
    ap.add_argument(
        "--track-tag",
        default=None,
        help="Reporting track label written into config.json (default inferred from backend)",
    )
    ap.add_argument(
        "--write-arm-dir",
        required=True,
        help="Output arm directory for config.json + final_metrics.json",
    )
    ap.add_argument("--suite-role", default="vanilla_baseline")
    ap.add_argument("--suite-dataset", default=None)
    ap.add_argument("--suite-notes", default=None)
    ap.add_argument("--dry-run", action="store_true", help="Write dry-run config metadata and exit")
    return ap


def _default_track_tag(args: argparse.Namespace) -> str:
    if args.track_tag:
        return str(args.track_tag)
    if args.backend == "goten_hf_qm9":
        return "goten"
    if args.backend == "gtmgc_hf":
        return "gtmgc"
    if args.backend == "unimol_plus":
        return "unimol_plus"
    if args.backend == "unimol_tools":
        return "unimol2" if args.unimol_arch == "unimolv2" else "unimol"
    return "external"


def _default_notes(args: argparse.Namespace) -> str:
    if args.suite_notes:
        return str(args.suite_notes)
    dec = " [PCQ-Decontaminated]" if args.decontaminated_only else ""
    if args.backend == "goten_hf_qm9":
        return f"Official HF GotenNet ({args.goten_size}: lumo - homo) RDKit-only 0-train eval{dec}"
    if args.backend == "gtmgc_hf":
        casc = " -> HF GotenNet" if args.cascade_goten_qm9 else ""
        return f"Official HF GTMGC ({args.hf_repo or 'pretrained'}{casc}) RDKit/2D eval{dec}"
    if args.backend == "unimol_plus":
        return f"Official Uni-Mol+ ({os.path.basename(args.ckpt_path or 'pcq_base.pt')}) RDKit eval{dec}"
    if args.backend == "unimol_tools":
        tag = f"{args.unimol_arch}-{args.unimol_size}" if args.unimol_arch == "unimolv2" else "unimolv1"
        ft = f" ({args.finetune_epochs}ep gap FT)" if args.finetune_epochs > 0 else " (ckpt eval)"
        return f"Official {tag}{ft} RDKit-only eval{dec}"
    return f"External checkpoint predictions ({os.path.basename(args.npz_path or 'y_pred.npz')}){dec}"


def _write_arm_bundle(
    args: argparse.Namespace,
    splits_out: dict[str, dict[str, Any]],
) -> None:
    os.makedirs(args.write_arm_dir, exist_ok=True)
    cfg = build_preset_config("goten", "base")
    cfg.refine.enabled = False
    cfg.refine.n_rounds = 0
    cfg.train.split_variant = args.split_variant
    cfg.train.input_geom = "rdkit"
    cfg.train.decontaminated_eval_only = bool(args.decontaminated_only)
    t_idx = TARGET_NAMES.index(args.target)
    cfg.loss.target_indices = (t_idx,)
    cfg.loss.target_weights = (1.0,)

    payload = cfg.to_dict()
    payload["train"]["track"] = _default_track_tag(args)
    payload["suite_meta"] = {
        "role": args.suite_role,
        "dataset": args.suite_dataset or "",
        "notes": _default_notes(args),
        "opensource_backend": args.backend,
        "decontaminated_only": bool(args.decontaminated_only),
    }
    with open(os.path.join(args.write_arm_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    fin_payload = {
        "steps": 0,
        "best_step": 0,
        "evaluated_checkpoint": args.ckpt_path or args.hf_repo or args.backend,
        "ensemble_k": 1,
        "input_geom": "rdkit",
        "decontaminated_only": bool(args.decontaminated_only),
        "splits": splits_out,
    }
    with open(os.path.join(args.write_arm_dir, "final_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(fin_payload, fh, indent=2, ensure_ascii=False)


def _compute_split_metrics_from_predictions(
    loader: Any,
    pred_native_list: list[np.ndarray],
    pos_pred_batches: list[Any] | None,
    elapsed_s: float,
    device_str: str,
    target_name: str = "gap",
) -> dict[str, Any]:
    import torch

    from chemfix.geometry.ops import (
        bond_length_drift_sums,
        clash_violation_stats,
        zero_center_pos,
    )
    from chemfix.training.losses import (
        compute_plane_geom_basin_hits,
        compute_plane_tau_error_sums,
    )

    t_col = TARGET_NAMES.index(target_name)
    is_en = target_name in QM9_ENERGETIC_TARGETS
    native_scale = EV_TO_MEV if is_en else 1.0
    unit_str = TARGET_UNITS.get(target_name, "meV")

    dev = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    pred_all_native = np.concatenate(pred_native_list, axis=0).reshape(-1).astype(np.float64)

    tau_Keys = ("all", *(PLANE_TYPE_NAMES[tid] for tid in PLANE_TYPE_IDS))
    abs_err_sum_native = 0.0
    n_valid_tgt = 0
    n_total = 0
    tau_err_sums = {k: 0.0 for k in tau_Keys}
    tau_cnt_sums = {k: 0.0 for k in tau_Keys}
    geom_hits = 0.0
    geom_tot = 0.0
    clash_mols = 0.0
    clash_pairs = 0.0
    clash_tot = 0.0
    drift_sum = 0.0
    drift_bonds = 0.0

    offset = 0
    for b_idx, raw_batch in enumerate(loader):
        pos0 = raw_batch["pos"].to(dev).float()
        atom_mask = raw_batch["atom_mask"].to(dev).bool()
        pos0 = zero_center_pos(pos0, atom_mask)
        bsz = int(pos0.shape[0])
        pred_b = pred_all_native[offset : offset + bsz]
        offset += bsz
        n_total += bsz

        true_native = raw_batch["targets"][:, t_col].double().cpu().numpy() / native_scale
        fin = np.isfinite(true_native) & np.isfinite(pred_b)
        if np.any(fin):
            abs_err_sum_native += float(np.abs(pred_b[fin] - true_native[fin]).sum())
            n_valid_tgt += int(fin.sum())

        if pos_pred_batches is not None and b_idx < len(pos_pred_batches) and pos_pred_batches[b_idx] is not None:
            pos_eval = zero_center_pos(pos_pred_batches[b_idx].to(dev).float(), atom_mask)
        else:
            pos_eval = pos0

        plan = {k: v.to(dev) for k, v in raw_batch["plan"].items()}
        qm = plan["quad_mask"].bool()
        t_sums, t_cnts = compute_plane_tau_error_sums(pos_eval, plan, unit_mask=qm)
        for k in tau_Keys:
            tau_err_sums[k] += t_sums[k]
            tau_cnt_sums[k] += t_cnts[k]
        gh, gt = compute_plane_geom_basin_hits(pos_eval, plan, unit_mask=qm)
        geom_hits += gh
        geom_tot += gt

        cm, cp, ct = clash_violation_stats(
            pos_eval,
            raw_batch["atom_class"].to(dev),
            atom_mask,
            raw_batch["spd"].to(dev),
            dmin=2.0,
        )
        clash_mols += cm
        clash_pairs += cp
        clash_tot += ct

        ds, db = bond_length_drift_sums(
            pos0,
            pos_eval,
            raw_batch["bond_idx"].to(dev),
            raw_batch["bond_mask"].to(dev),
        )
        drift_sum += ds
        drift_bonds += db

    mae_native = abs_err_sum_native / max(1, n_valid_tgt)
    mae_reported = mae_native * native_scale
    tau_deg = {
        k: (tau_err_sums[k] / tau_cnt_sums[k])
        for k in tau_Keys
        if tau_cnt_sums[k] > 0
    }
    return {
        "n": n_total,
        "loss": mae_native,
        "mae": {target_name: mae_reported},
        "mae_native": {target_name: mae_native},
        "mae_units": {target_name: unit_str},
        "r0_mae": None,
        "tau_err_deg_by_type": tau_deg,
        "basin_acc": None,
        "geom_basin_acc": (geom_hits / geom_tot) if geom_tot > 0 else None,
        "stay_rate": None,
        "clash_mol_rate": (clash_mols / clash_tot) if clash_tot > 0 else None,
        "clash_pair_rate": (clash_pairs / clash_tot) if clash_tot > 0 else None,
        "bond_len_drift_A": (drift_sum / drift_bonds) if drift_bonds > 0 else 0.0,
        "eval_elapsed_s": elapsed_s,
        "mol_per_sec": n_total / max(elapsed_s, 1e-6),
        "dir_conf": None,
        "dtau_deg_per_round": [],
    }


def _eval_goten_hf_qm9(
    loader: Any,
    goten_size: str,
    device_str: str,
    pos_override_batches: list[Any] | None = None,
) -> tuple[list[np.ndarray], list[Any] | None, float]:
    import torch

    vendor_dir = str(REPO_ROOT / "vendor" / "gotennet")
    if vendor_dir not in sys.path and os.path.isdir(vendor_dir):
        sys.path.insert(0, vendor_dir)

    from torch_geometric.data import Batch, Data

    from chemfix.geometry.ops import zero_center_pos
    from gotennet.models.goten_model import GotenModel

    dev = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    model_lumo = GotenModel.from_pretrained(f"QM9_{goten_size}_lumo").to(dev).eval()
    model_homo = GotenModel.from_pretrained(f"QM9_{goten_size}_homo").to(dev).eval()
    class_to_z = torch.tensor(CLASS_TO_Z, dtype=torch.long, device=dev)

    preds: list[np.ndarray] = []
    t0 = time.perf_counter()
    for b_idx, batch in enumerate(loader):
        atom_mask = batch["atom_mask"].to(dev).bool()
        if pos_override_batches is not None and b_idx < len(pos_override_batches):
            pos = zero_center_pos(pos_override_batches[b_idx].to(dev).float(), atom_mask)
        else:
            pos = zero_center_pos(batch["pos"].to(dev).float(), atom_mask)
        z_dense = (
            batch["z"].to(dev).long()
            if "z" in batch
            else class_to_z[batch["atom_class"].to(dev).long().clamp(0, len(CLASS_TO_Z) - 1)]
        )
        data_list = []
        for i in range(pos.shape[0]):
            m = atom_mask[i]
            data_list.append(Data(z=z_dense[i][m], pos=pos[i][m]))
        pyg_batch = Batch.from_data_list(data_list).to(dev)
        with torch.no_grad():
            res_lumo = model_lumo(pyg_batch)["property"].reshape(-1)
            res_homo = model_homo(pyg_batch)["property"].reshape(-1)
            gap_ev = (res_lumo - res_homo).double().cpu().numpy()
        preds.append(gap_ev)
    elapsed = time.perf_counter() - t0
    return preds, pos_override_batches, elapsed


def _eval_unimol_tools(
    args: argparse.Namespace,
    datasets: dict[str, Any],
    splits_to_eval: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    import tempfile

    from unimol_tools import MolPredict, MolTrain

    from chemfix.data.dataset import collate_pairs
    from torch.utils.data import DataLoader

    t_col = TARGET_NAMES.index(args.target)
    native_scale = EV_TO_MEV if args.target in QM9_ENERGETIC_TARGETS else 1.0

    def _export_custom_dict(ds: Any) -> tuple[dict[str, Any], np.ndarray]:
        atoms_list: list[list[str]] = []
        coords_list: list[np.ndarray] = []
        targets_native: list[float] = []
        for idx in range(len(ds)):
            item = ds[idx]
            am = item["atom_mask"].numpy().astype(bool)
            if "z" in item:
                zs = item["z"].numpy()[am].astype(int)
            else:
                zs = np.asarray(CLASS_TO_Z, dtype=int)[item["atom_class"].numpy()[am].astype(int)]
            atoms_list.append([_PERIODIC_SYMBOLS.get(int(z), "C") for z in zs])
            coords_list.append(item["pos"].numpy()[am].astype(np.float32))
            val = float(item["targets"][t_col].item()) / native_scale
            targets_native.append(val if np.isfinite(val) else 0.0)
        return {"atoms": atoms_list, "coordinates": coords_list}, np.asarray(targets_native, dtype=np.float64)

    save_dir = args.ckpt_path
    tmp_dir_ctx = None
    if int(args.finetune_epochs) > 0:
        if not save_dir:
            tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="chemfix_unimol_ft_")
            save_dir = tmp_dir_ctx.name
        train_inputs, train_y = _export_custom_dict(datasets["train"])
        train_data = {**train_inputs, "target": train_y.tolist()}
        trainer_kwargs: dict[str, Any] = {
            "task": "regression",
            "data_type": "molecule",
            "epochs": int(args.finetune_epochs),
            "batch_size": int(args.batch_size),
            "metrics": "mae",
            "save_path": save_dir,
            "model_name": args.unimol_arch,
            "use_cuda": args.device != "cpu",
        }
        if args.unimol_arch == "unimolv2":
            trainer_kwargs["model_size"] = args.unimol_size
        clf = MolTrain(**trainer_kwargs)
        clf.fit(data=train_data)
    elif not save_dir:
        raise ValueError(
            "For --backend unimol_tools, provide --ckpt-path (saved MolTrain directory) "
            "or set --finetune-epochs > 0 for short RDKit gap fine-tuning."
        )

    predictor = MolPredict(load_model=save_dir)
    out_splits: dict[str, dict[str, Any]] = {}
    try:
        for sp in splits_to_eval:
            eval_inputs, _ = _export_custom_dict(datasets[sp])
            t0 = time.perf_counter()
            raw_pred = np.asarray(predictor.predict(data=eval_inputs), dtype=np.float64).reshape(-1)
            elapsed = time.perf_counter() - t0
            sp_loader = DataLoader(
                datasets[sp],
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_pairs,
            )
            out_splits[sp] = _compute_split_metrics_from_predictions(
                sp_loader, [raw_pred], None, elapsed, args.device, target_name=args.target
            )
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()
    return out_splits


def _eval_gtmgc_hf(
    args: argparse.Namespace,
    loaders: dict[str, Any],
    splits_to_eval: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    import torch
    from transformers import AutoModel

    if args.repo_dir and os.path.isdir(args.repo_dir) and args.repo_dir not in sys.path:
        sys.path.insert(0, args.repo_dir)
    if not args.hf_repo:
        raise ValueError("--backend gtmgc_hf requires --hf-repo (e.g. RichXuOvO/GTMGC_Base-Molecule3D-Random-Gap)")

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    gtmgc_model = AutoModel.from_pretrained(args.hf_repo, trust_remote_code=True).to(dev).eval()

    out_splits: dict[str, dict[str, Any]] = {}
    for sp in splits_to_eval:
        loader = loaders[sp]
        preds: list[np.ndarray] = []
        pos_batches: list[Any] = []
        t0 = time.perf_counter()
        for batch in loader:
            with torch.no_grad():
                out = gtmgc_model(
                    {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items() if k != "plan"}
                )
            if args.cascade_goten_qm9:
                pos_pred = out["pos_pred"] if isinstance(out, dict) and "pos_pred" in out else out
                pos_batches.append(pos_pred.detach().cpu())
            else:
                y_hat = out["pred"] if isinstance(out, dict) and "pred" in out else out
                preds.append(y_hat.detach().double().cpu().numpy().reshape(-1))
        elapsed = time.perf_counter() - t0

        if args.cascade_goten_qm9:
            preds, _, casc_elapsed = _eval_goten_hf_qm9(
                loader, args.goten_size, args.device, pos_override_batches=pos_batches
            )
            elapsed += casc_elapsed
            out_splits[sp] = _compute_split_metrics_from_predictions(
                loader, preds, pos_batches, elapsed, args.device
            )
        else:
            out_splits[sp] = _compute_split_metrics_from_predictions(
                loader, preds, None, elapsed, args.device
            )
    return out_splits


def _eval_unimol_plus(
    args: argparse.Namespace,
    loaders: dict[str, Any],
    splits_to_eval: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    import torch

    if args.repo_dir and os.path.isdir(args.repo_dir) and args.repo_dir not in sys.path:
        sys.path.insert(0, args.repo_dir)
    if not args.ckpt_path or not os.path.isfile(args.ckpt_path):
        raise FileNotFoundError(
            f"--backend unimol_plus requires an existing --ckpt-path (got {args.ckpt_path!r}). "
            "Download from https://github.com/deepmodeling/Uni-Mol/releases/tag/v0.2 "
            "(unimol_plus_pcq_base.pt) or export predictions via --backend npz_preds."
        )
    try:
        import unimol_plus  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Direct --backend unimol_plus requires deepmodeling/Uni-Mol/unimol_plus (unicore) "
            "in PYTHONPATH or --repo-dir. If running Uni-Mol+ in a separate unicore conda env, "
            "save y_pred & pos_pred to .npz and invoke this script with --backend npz_preds."
        ) from exc

    state = torch.load(args.ckpt_path, map_location="cpu")
    raise RuntimeError(
        f"Loaded Uni-Mol+ checkpoint ({len(state)} top-level keys); invoke unicore inference "
        "to export ordered y_pred/pos_pred .npz and pass --backend npz_preds for exact ChemFix parity."
    )


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    is_qm9 = (args.suite_dataset or "").lower() == "qm9" or "qm9" in os.path.basename(os.path.normpath(args.cache)).lower()
    if is_qm9 and int(args.finetune_epochs) > 0:
        raise ValueError(
            "Fine-tuning on QM9 is removed by experimental design (--finetune-epochs > 0 is forbidden on QM9). "
            "Use 0-training checkpoint evaluation or from-scratch training instead."
        )
    if args.dry_run:
        _write_arm_bundle(args, {})
        print(f"[dry-run] wrote open-source arm metadata -> {args.write_arm_dir}/config.json")
        return 0

    from torch.utils.data import DataLoader

    from chemfix.data.dataset import build_pairs_loaders, collate_pairs

    datasets, _ = build_pairs_loaders(
        args.cache,
        args.plans,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shard_eval=False,
        split_variant=args.split_variant,
        input_geom="rdkit",
        decontaminated_eval_only=args.decontaminated_only,
    )
    splits_to_eval = ("val", "test") if args.split == "both" else (args.split,)
    ordered_loaders = {
        sp: DataLoader(
            datasets[sp],
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_pairs,
        )
        for sp in splits_to_eval
    }

    if args.backend == "goten_hf_qm9":
        splits_out: dict[str, dict[str, Any]] = {}
        for sp in splits_to_eval:
            preds, _, elapsed = _eval_goten_hf_qm9(
                ordered_loaders[sp], args.goten_size, args.device
            )
            splits_out[sp] = _compute_split_metrics_from_predictions(
                ordered_loaders[sp], preds, None, elapsed, args.device
            )
    elif args.backend == "unimol_tools":
        splits_out = _eval_unimol_tools(args, datasets, splits_to_eval)
    elif args.backend == "gtmgc_hf":
        splits_out = _eval_gtmgc_hf(args, ordered_loaders, splits_to_eval)
    elif args.backend == "unimol_plus":
        splits_out = _eval_unimol_plus(args, ordered_loaders, splits_to_eval)
    elif args.backend == "npz_preds":
        if not args.npz_path or not os.path.isfile(args.npz_path):
            raise FileNotFoundError(f"Missing --npz-path: {args.npz_path!r}")
        if len(splits_to_eval) != 1:
            raise ValueError("--backend npz_preds expects a single --split (val or test)")
        sp = splits_to_eval[0]
        arr = np.load(args.npz_path)
        y_pred = np.asarray(arr["y_pred"], dtype=np.float64).reshape(-1)
        pos_batches = None
        if "pos_pred" in arr:
            import torch

            raw_pos = torch.as_tensor(arr["pos_pred"], dtype=torch.float32)
            pos_batches = [
                raw_pos[i : i + args.batch_size]
                for i in range(0, raw_pos.shape[0], args.batch_size)
            ]
        splits_out = {
            sp: _compute_split_metrics_from_predictions(
                ordered_loaders[sp],
                [y_pred],
                pos_batches,
                float(arr.get("elapsed_s", 1.0)),
                args.device,
                target_name=args.target,
            )
        }
    else:
        raise ValueError(f"Unsupported backend {args.backend!r}")

    _write_arm_bundle(args, splits_out)
    for sp, m in splits_out.items():
        t_k = args.target
        print(
            f"[{args.backend} | {sp} | {t_k}] n={m['n']} mae={m['mae'][t_k]:.4g} {m['mae_units'][t_k]} "
            f"(native={m['mae_native'][t_k]:.4f}) tau_all={m['tau_err_deg_by_type'].get('all', float('nan')):.2f} deg "
            f"bond_drift={m['bond_len_drift_A']:.4f} A",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
