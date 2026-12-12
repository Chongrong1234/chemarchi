"""Unified DDP-native command-line interface for chemfix.

Subcommands:
  convert       Stream-convert pairs JSONL(.gz) into memory-mapped cache & surgery plans
  validate      Verify converted cache & plan binary integrity and SO(3) depth order
  calibrate     Audit empirical DFT dihedral distributions against calibrated basin centers
  anchor-audit  Analyze anchor atom distance |p_a - p_d| vs dihedral angle tau
  train         Launch single-GPU or multi-GPU/multi-node DDP closed-loop training
  evaluate      Evaluate a saved checkpoint (supports multi-GPU sharded DDP evaluation)
  smoke         Run end-to-end verification checks (single-process or torchrun DDP)
  summarize     Aggregate completed experiment runs into Main & Ablation Tables (MD/CSV/JSON)
  upload        Upload dataset folders to ModelScope Hub via MODELSCOPE_API_TOKEN
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from typing import Any

from .. import __version__
from ..config import (
    DEMOL_PRESETS,
    GOTEN_PRESETS,
    ExperimentConfig,
    apply_overrides,
    build_preset_config,
    parse_kv_pairs,
)
from ..data import (
    audit_anchor_distance_vs_tau,
    calibrate_basins_from_jsonl,
    calibrate_basins_from_plans,
    convert_pairs_to_cache,
    validate_pairs_cache,
)
from ..reporting import summarize_experiment_suite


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
        "--allow-no-rdkit",
        action="store_true",
        help="Allow pure-NumPy featurization fallback when RDKit is not installed",
    )

    # --- validate ---
    p_val = sub.add_parser("validate", help="Validate converted cache + plans integrity")
    p_val.add_argument("--cache", required=True, help="Cache directory")
    p_val.add_argument("--plans", required=True, help="Plans directory")
    p_val.add_argument("--sample-size", type=int, default=200)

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

    # --- train ---
    p_tr = sub.add_parser("train", help="Run closed-loop training (single-GPU or torchrun/SLURM DDP)")
    p_tr.add_argument("--track", choices=("demol", "goten"), default=None)
    p_tr.add_argument("--config", default=None, help="Path to JSON config file or run directory")
    p_tr.add_argument(
        "--preset",
        default=None,
        help=f"Named preset (demol: {sorted(DEMOL_PRESETS)}; goten: {sorted(GOTEN_PRESETS)})",
    )
    p_tr.add_argument("--cache", required=True, help="Converted cache directory")
    p_tr.add_argument("--plans", required=True, help="Converted surgery plans directory")
    p_tr.add_argument("--out-dir", default=None, help="Output run directory")
    p_tr.add_argument("--backbone-ckpt", default=None, help="Optional warm-start backbone checkpoint")
    p_tr.add_argument("--resume", default=None, help="Resume full trainer state from checkpoint")
    p_tr.add_argument("--device", default="cuda", help="Device (cuda | cpu)")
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
    p_ev.add_argument("--split", choices=("train", "val", "test"), default="val")
    p_ev.add_argument("--batch-size", type=int, default=32)
    p_ev.add_argument("--num-workers", type=int, default=2)
    p_ev.add_argument("--rounds", type=int, default=None, help="Optional refinement rounds override")
    p_ev.add_argument("--no-ema", action="store_true", help="Evaluate raw weights instead of EMA")
    p_ev.add_argument("--device", default="cuda")
    p_ev.add_argument("--out", default=None, help="Optional JSON output path")

    # --- smoke ---
    p_sm = sub.add_parser("smoke", help="Run end-to-end closed-loop self-test (single-GPU or torchrun DDP)")
    p_sm.add_argument("--track", choices=("demol", "goten"), default="demol")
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

    # --- upload ---
    p_up = sub.add_parser("upload", help="Upload dataset folder to ModelScope Hub")
    p_up.add_argument("--local-dir", required=True)
    p_up.add_argument("--repo-id", required=True, help="ModelScope dataset repo ID (e.g. user/dataset)")
    p_up.add_argument("--path-in-repo", default="")
    p_up.add_argument("--token", default=os.environ.get("MODELSCOPE_API_TOKEN"))
    p_up.add_argument("--commit-message", default=None)

    return ap


def _resolve_experiment_config(args: argparse.Namespace) -> ExperimentConfig:
    track = args.track or "demol"
    if args.config is not None:
        exp_cfg = ExperimentConfig.load(args.config)
        if args.track is not None:
            exp_cfg.train.track = args.track
        if args.preset is not None:
            preset_cfg = build_preset_config(track=exp_cfg.train.track, preset=args.preset)
            if exp_cfg.train.track == "demol":
                exp_cfg.demol = preset_cfg.demol
            else:
                exp_cfg.goten = preset_cfg.goten
            exp_cfg.refine.hidden_dim = preset_cfg.refine.hidden_dim
    else:
        preset = args.preset or ("production" if track == "demol" else "base")
        exp_cfg = build_preset_config(track=track, preset=preset)

    exp_cfg.train = apply_overrides(exp_cfg.train, parse_kv_pairs(args.set_train))
    exp_cfg.refine = apply_overrides(exp_cfg.refine, parse_kv_pairs(args.set_refine))
    exp_cfg.loss = apply_overrides(exp_cfg.loss, parse_kv_pairs(args.set_loss))
    if exp_cfg.train.track == "demol":
        exp_cfg.demol = apply_overrides(exp_cfg.demol, parse_kv_pairs(args.set_model))
    else:
        exp_cfg.goten = apply_overrides(exp_cfg.goten, parse_kv_pairs(args.set_model))
        if args.backbone_ckpt:
            exp_cfg.goten.pretrained_ckpt = args.backbone_ckpt

    if args.out_dir is not None:
        exp_cfg.train.out_dir = args.out_dir
    return exp_cfg


def _cmd_train(args: argparse.Namespace) -> int:
    from ..data.dataset import build_pairs_loaders, cycling_loader
    from ..models import DeMolTrack, build_track_model, summarize_parameters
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

    exp_cfg = _resolve_experiment_config(args)
    dist_ctx = init_distributed(args.device)
    # Identical base seed across all ranks guarantees identical model initialization
    set_seed(exp_cfg.train.seed)

    if dist_ctx.is_main:
        os.makedirs(exp_cfg.train.out_dir, exist_ok=True)
    dist_barrier(dist_ctx)

    logger = RankZeroLogger(exp_cfg.train.out_dir, enabled=dist_ctx.is_main)
    try:
        env = describe_environment(dist_ctx.device, dist_ctx)
        logger(f"[chemfix] track={exp_cfg.train.track} out_dir={exp_cfg.train.out_dir}")
        logger(f"[chemfix] env={env}")

        model = build_track_model(exp_cfg, device="cpu")
        param_summary = summarize_parameters(model)
        logger(
            f"[chemfix] parameters: total={int(param_summary['total']) / 1e6:.2f}M "
            f"trainable={int(param_summary['trainable']) / 1e6:.2f}M"
        )

        if args.backbone_ckpt and isinstance(model, DeMolTrack):
            missing, _ = model.load_pretrained_backbone(args.backbone_ckpt)
            logger(f"[chemfix] warm-started DeMol backbone ({len(missing)} head/IC keys init fresh)")

        if args.dry_run:
            if dist_ctx.is_main:
                exp_cfg.save(os.path.join(exp_cfg.train.out_dir, "config.json"))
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
        )
        logger(
            f"[chemfix] splits: train={len(datasets['train'])} "
            f"val={len(datasets['val'])} test={len(datasets['test'])}"
        )

        standardizer = TargetStandardizer.fit(datasets["train"].target_matrix())
        if dist_ctx.is_main:
            exp_cfg.save(os.path.join(exp_cfg.train.out_dir, "config.json"))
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

        final_metrics: dict[str, Any] = {}
        for split in ("val", "test"):
            m = trainer.evaluate(loaders[split])
            final_metrics[split] = m
            mae_str = " ".join(f"{k}_mae={v:.4g}" for k, v in m["mae"].items())
            logger(f"[{split}] n={m['n']} loss={m['loss']:.5g} {mae_str}")

        if dist_ctx.is_main:
            write_json(
                os.path.join(exp_cfg.train.out_dir, "final_metrics.json"),
                {
                    "steps": result["steps"],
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
    from ..models import build_track_model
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

        model = build_track_model(exp_cfg, device="cpu")
        std = (
            TargetStandardizer.from_state_dict(payload["standardizer"])
            if payload.get("standardizer") is not None
            else None
        )
        trainer = ClosedLoopTrainer(model, exp_cfg, standardizer=std, dist_ctx=dist_ctx)
        trainer.load_checkpoint(args.checkpoint, restore_optimizer=False)

        _, loaders = build_pairs_loaders(
            args.cache,
            args.plans,
            args.batch_size,
            num_workers=args.num_workers,
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
            shard_eval=True,
        )
        metrics = trainer.evaluate(
            loaders[args.split],
            use_ema=not args.no_ema,
            n_rounds_override=args.rounds,
        )
        if dist_ctx.is_main:
            print(
                f"[{args.split}] world_size={dist_ctx.world_size} "
                f"n={metrics['n']} loss={metrics['loss']:.5g} mae={metrics['mae']}",
                flush=True,
            )
            if metrics["r0_mae"] is not None:
                print(f"[{args.split}] r0_mae={metrics['r0_mae']}", flush=True)
            if metrics["tau_err_deg_by_type"]:
                print(f"[{args.split}] tau_err_deg={metrics['tau_err_deg_by_type']}", flush=True)
            if args.out:
                write_json(args.out, metrics)
        dist_barrier(dist_ctx)
        return 0
    finally:
        cleanup_distributed(dist_ctx)


def _write_synthetic_smoke_cache(cache_dir: str, plans_dir: str, n_mols: int = 16) -> None:
    """Create a synthetic multi-molecule cache + plans (including rigid 0-plane molecules)."""
    import json

    import numpy as np

    from ..chem.dihedral import compute_dihedral_deg

    records = []
    for idx in range(n_mols):
        angle = 0.3 + 0.15 * idx
        pos = [
            [0.0, 1.4, 0.0],
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [
                1.5 + 0.5 * float(np.cos(angle)),
                1.3 * float(np.cos(angle)),
                1.3 * float(np.sin(angle)),
            ],
        ]
        tau_trainer = compute_dihedral_deg((0, 1, 2, 3), np.asarray(pos))
        # Include occasional rigid 0-plane molecules to exercise DDP zero-plane stability!
        planes = (
            []
            if (idx % 5 == 4)
            else [
                {
                    "type": 2,
                    "u": 1,
                    "v": 2,
                    "side": [3],
                    "depth": 1,
                    "order": 0,
                    "ring_size": 0,
                    "tau_r": -tau_trainer,
                    "tau_d": -180.0,
                }
            ]
        )
        rec = {
            "key": idx,
            "z": [6, 6, 6, 6],
            "pos": pos,
            "bonds": [[0, 1, 1, 0], [1, 2, 1, 0], [2, 3, 1, 0]],
            "gap": 5.0 + 0.1 * idx,
            "planes": planes,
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

    if args.track == "goten" and not vendor_goten_available():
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
            allow_no_rdkit=args.allow_no_rdkit,
        )
        return 0

    if args.command == "validate":
        report = validate_pairs_cache(
            args.cache,
            args.plans,
            sample_size=args.sample_size,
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

    if args.command == "train":
        return _cmd_train(args)

    if args.command == "evaluate":
        return _cmd_evaluate(args)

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

    if args.command == "upload":
        return _cmd_upload(args)

    parser.error(f"Unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
