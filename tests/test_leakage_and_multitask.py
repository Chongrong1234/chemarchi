"""Unit tests for anti-leakage pipeline, full multi-task completion, and main-only suite."""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from chemfix.cli.main import _resolve_experiment_config, build_parser
from chemfix.config import (
    ALL_EXTERNAL_BASELINE_TRACKS,
    FRAMEWORK_TRACK_ALIASES,
    ExperimentConfig,
    RefineConfig,
    apply_overrides,
    build_preset_config,
    normalize_track_name,
)
from chemfix.constants import (
    DATASET_TASKS,
    M3D_TASKS,
    N_TARGETS,
    PCQ_TASKS,
    QM9_TASKS,
    TARGET_NAMES,
)
from chemfix.data import (
    audit_cache_leakage,
    backfill_cache_targets,
    build_qm9_raw_to_goten_map,
    convert_pairs_to_cache,
    disambiguate_multishard_indices,
    load_qm9_uncharacterized_0based,
    make_goten_qm9_split,
    resolve_qm9_goten_zero_leakage_split,
)
from chemfix.reporting import build_experiment_manifest


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class LeakageAndMultiTaskTests(unittest.TestCase):
    def test_canonical_dataset_task_definitions(self) -> None:
        self.assertEqual(PCQ_TASKS, ("gap",))
        self.assertEqual(M3D_TASKS, ("mu", "homo", "lumo", "gap"))
        self.assertEqual(len(QM9_TASKS), 12)
        self.assertEqual(QM9_TASKS, TARGET_NAMES)
        self.assertEqual(DATASET_TASKS["m3d_scaffold"], M3D_TASKS)

    def test_qm9_raw_gdb9_zero_leakage_split_alignment(self) -> None:
        unchar = load_qm9_uncharacterized_0based()
        self.assertEqual(len(unchar), 3054)
        self.assertIn(58, unchar)   # 1-based GDB-9 index 59
        self.assertIn(61, unchar)   # 1-based GDB-9 index 62

        raw_map = build_qm9_raw_to_goten_map()
        self.assertEqual(len(raw_map), 133_885)
        self.assertEqual(int((raw_map >= 0).sum()), 130_831)
        self.assertEqual(int((raw_map == -1).sum()), 3_054)

        all_raw_keys = np.arange(133_885, dtype=np.int64)
        sp = resolve_qm9_goten_zero_leakage_split(all_raw_keys, seed=1, force_raw_gdb9=True)
        self.assertEqual(int((sp == -1).sum()), 3_054)
        self.assertEqual(int((sp == 0).sum()), 110_000)
        self.assertEqual(int((sp == 1).sum()), 10_000)
        self.assertEqual(int((sp == 2).sum()), 10_831)

        # Verify exact parity with GotenNet seed=1 split on the 130,831 valid entries
        ref = make_goten_qm9_split(130_831, seed=1)
        valid_mask = raw_map >= 0
        np.testing.assert_array_equal(sp[valid_mask], ref)

    def test_multishard_index_disambiguation(self) -> None:
        raw = np.array([0, 5, 10, 0, 3, 9, 0, 4], dtype=np.int64)
        uids, n_shards = disambiguate_multishard_indices(raw, shard_stride=1_000_000)
        self.assertEqual(n_shards, 3)
        self.assertEqual(len(np.unique(uids)), len(raw))
        np.testing.assert_array_equal(
            uids,
            np.array([0, 5, 10, 1_000_000, 1_000_003, 1_000_009, 2_000_000, 2_000_004]),
        )

    def test_sidecar_multitask_enrichment_and_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Test QM9 12-task sidecar enrichment during convert_pairs_to_cache
            qm9_dir = os.path.join(tmp, "qm9_pairs")
            os.makedirs(qm9_dir, exist_ok=True)
            dense = np.full((20, N_TARGETS), np.nan, dtype=np.float64)
            valid_m = np.ones(20, dtype=bool)
            for k in range(20):
                dense[k] = np.arange(N_TARGETS, dtype=np.float64) * 10.0 + k
            np.savez_compressed(
                os.path.join(qm9_dir, "qm9_all_targets.npz"),
                targets_mev_and_native=dense,
                valid_gdb9_mask=valid_m,
            )
            jsonl_p = os.path.join(qm9_dir, "train.jsonl")
            with open(jsonl_p, "w", encoding="utf-8") as fh:
                for k in range(6):
                    rec = {
                        "key": k,
                        "z": [6, 6],
                        "pos": [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
                        "bonds": [[0, 1, 1, 0]],
                        "gap": 0.1,
                        "planes": [],
                    }
                    fh.write(json.dumps(rec) + "\n")

            c_out = os.path.join(tmp, "qm9_cache")
            p_out = os.path.join(tmp, "qm9_plans")
            stats = convert_pairs_to_cache(
                jsonl_p, c_out, p_out, gap_unit="ha", allow_no_rdkit=True, verbose=False
            )
            self.assertEqual(stats["sidecar_targets"]["kind"], "qm9_12_tasks")
            t_arr = np.load(os.path.join(c_out, "targets.npy"))
            self.assertEqual(t_arr.shape, (6, 12))
            self.assertTrue(np.isfinite(t_arr).all())
            np.testing.assert_allclose(t_arr[3], dense[3])

            leak_rep = audit_cache_leakage(c_out)
            self.assertTrue(leak_rep.ok)

            # 2. Test M3D 4-task backfill on multi-shard disambiguated cache
            m3d_dir = os.path.join(tmp, "m3d_pairs")
            os.makedirs(m3d_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(m3d_dir, "m3d_all_targets.npz"),
                shard_offsets=np.array([0, 4, 8], dtype=np.int64),
                shard_stride=np.int64(1_000_000),
                mu=np.arange(8, dtype=np.float32) + 1.5,
                homo_mev=np.arange(8, dtype=np.float32) - 6000.0,
                lumo_mev=np.arange(8, dtype=np.float32) - 1500.0,
                gap_mev=np.arange(8, dtype=np.float32) + 4500.0,
            )
            m3d_cache = os.path.join(tmp, "m3d_cache")
            os.makedirs(m3d_cache, exist_ok=True)
            init_t = np.full((2, N_TARGETS), np.nan, dtype=np.float64)
            init_t[:, TARGET_NAMES.index("gap")] = [4501.0, 4506.0]
            np.save(os.path.join(m3d_cache, "targets.npy"), init_t)
            np.save(
                os.path.join(m3d_cache, "index.npy"),
                np.array([1, 1_000_002], dtype=np.int64),
            )
            bf_info = backfill_cache_targets(m3d_cache, m3d_dir)
            self.assertEqual(bf_info["n_enriched"], 2)
            t_m3d = np.load(os.path.join(m3d_cache, "targets.npy"))
            self.assertAlmostEqual(float(t_m3d[0, TARGET_NAMES.index("mu")]), 2.5)
            self.assertAlmostEqual(float(t_m3d[1, TARGET_NAMES.index("mu")]), 7.5)
            self.assertAlmostEqual(float(t_m3d[1, TARGET_NAMES.index("homo")]), -5994.0)
            self.assertAlmostEqual(float(t_m3d[1, TARGET_NAMES.index("lumo")]), -1494.0)

    def test_zero_train_ablation_config_and_dipole_r2_auto_readout(self) -> None:
        rc = apply_overrides(
            RefineConfig(),
            {"forward_mode": "lock_nearest_basin", "surgery_order": "frozen_axis", "step_limit_deg": "30"},
        )
        self.assertEqual(rc.forward_mode, "lock_nearest_basin")
        self.assertEqual(rc.surgery_order, "frozen_axis")
        self.assertEqual(rc.step_limit_deg, 30.0)

        parser = build_parser()
        args_mu = parser.parse_args(
            ["train", "--track", "goten", "--preset", "smoke", "--cache", "c", "--plans", "p", "--target", "mu"]
        )
        cfg_mu = _resolve_experiment_config(args_mu)
        self.assertEqual(cfg_mu.goten.readout_mode, "dipole")
        self.assertFalse(cfg_mu.train.standardize_targets)

        args_r2 = parser.parse_args(
            ["train", "--track", "goten", "--preset", "smoke", "--cache", "c", "--plans", "p", "--target", "r2"]
        )
        cfg_r2 = _resolve_experiment_config(args_r2)
        self.assertEqual(cfg_r2.goten.readout_mode, "electronic_spatial_extent")
        self.assertFalse(cfg_r2.train.standardize_targets)

    def test_dual_framework_aliases_and_native_configs(self) -> None:
        self.assertEqual(normalize_track_name("chemfix_gnn"), "goten")
        self.assertEqual(normalize_track_name("chemfix_transformer"), "demol")
        self.assertEqual(FRAMEWORK_TRACK_ALIASES["chemfix_gnn"], "goten")
        self.assertEqual(FRAMEWORK_TRACK_ALIASES["chemfix_transformer"], "demol")

        parser = build_parser()
        args_gnn = parser.parse_args(
            ["train", "--track", "chemfix_gnn", "--preset", "smoke", "--cache", "c", "--plans", "p", "--target", "mu"]
        )
        cfg_gnn = _resolve_experiment_config(args_gnn)
        self.assertEqual(cfg_gnn.train.track, "goten")
        self.assertEqual(cfg_gnn.goten.readout_mode, "dipole")

        args_tf = parser.parse_args(
            ["train", "--track", "chemfix_transformer", "--preset", "smoke", "--cache", "c", "--plans", "p", "--target", "gap"]
        )
        cfg_tf = _resolve_experiment_config(args_tf)
        self.assertEqual(cfg_tf.train.track, "demol")

        root = _repo_root()
        for fw in ("gnn", "transformer"):
            for ds in ("pcq", "m3d", "qm9"):
                cfg_p = os.path.join(root, "configs", f"chemfix_{fw}_{ds}.json")
                self.assertTrue(os.path.isfile(cfg_p), msg=f"Missing {cfg_p}")
                loaded = ExperimentConfig.load(cfg_p)
                self.assertTrue(loaded.refine.enabled)
                self.assertEqual(loaded.refine.n_rounds, 3)
                if fw == "transformer" and ds == "qm9":
                    self.assertEqual(loaded.train.mask_ratio, 0.0)
                    self.assertEqual(loaded.train.coord_noise, 0.0)
                    self.assertEqual(loaded.loss.w_mask, 0.0)
                    self.assertEqual(loaded.loss.w_coord, 0.0)
                    self.assertEqual(loaded.loss.w_bond, 0.0)

    def test_main_all_tasks_manifest_and_shell_scripts(self) -> None:
        man = build_experiment_manifest(suite_mode="main_all_tasks", budget_profile="paper")
        # 2 PCQ + 10 M3D (5-col x 2 frameworks) + 24 QM9 (12 tasks x 2 native scratch frameworks; ZERO QM9 fine-tuning) = 36 trainings + 18 0-train ablations = 54
        self.assertEqual(man["n_train_arms"], 36)
        self.assertEqual(man["n_eval_only_arms"], 18)
        self.assertEqual(man["n_total_arms"], 54)
        qm9_arms = [a for a in man["arms"] if a["dataset"] == "qm9" and a["steps"] > 0]
        self.assertEqual(len(qm9_arms), 24)
        self.assertTrue(all(a["track"] in ("chemfix_gnn", "chemfix_transformer") for a in qm9_arms))
        self.assertFalse(any("复用" in a["purpose"] and "微调" in a["purpose"] for a in qm9_arms))

        qm9_nat = build_experiment_manifest(suite_mode="qm9_native_main", budget_profile="paper")
        self.assertEqual(qm9_nat["n_train_arms"], 168)
        self.assertEqual(qm9_nat["n_eval_only_arms"], 13)
        self.assertEqual(qm9_nat["n_total_arms"], 181)
        self.assertFalse(any("unimol" in a["track"] for a in qm9_nat["arms"]))

        # Verify ALL suite manifests have zero cross-dataset Uni-Mol/Uni-Mol2 fine-tuning
        for mode_name in ("main_all_tasks", "m3d_rdkit_main", "qm9_native_main", "gap_rdkit_sota"):
            m_chk = build_experiment_manifest(suite_mode=mode_name, budget_profile="paper")
            self.assertFalse(
                any(a["arm_id"].startswith("FT_") for a in m_chk["arms"]),
                msg=f"Found cross-dataset fine-tuning arm in {mode_name}",
            )

        root = _repo_root()
        for sh in glob.glob(os.path.join(root, "scripts", "*.sh")):
            chk = subprocess.run(["bash", "-n", sh], capture_output=True, text=True, check=False)
            self.assertEqual(chk.returncode, 0, msg=f"Syntax error in {sh}: {chk.stderr}")

        proc_list = subprocess.run(
            ["bash", os.path.join(root, "scripts", "run_main_all_tasks.sh")],
            cwd=root,
            env={**os.environ, "LIST_ONLY": "1", "PYTHON_BIN": sys.executable},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_list.returncode, 0, msg=proc_list.stderr)
        self.assertIn("36 个双框架主方法独立原生单任务训练", proc_list.stdout)
        self.assertIn("18 个零训练模块内部消融评估", proc_list.stdout)
        self.assertNotIn("E1_demol_qm9_", proc_list.stdout)

        for suite_script in ("run_qm9_native_suite.sh", "run_m3d_rdkit_suite.sh"):
            proc_reject = subprocess.run(
                ["bash", os.path.join(root, "scripts", suite_script)],
                cwd=root,
                env={**os.environ, "MODELS": "unimol2_ft", "PYTHON_BIN": sys.executable},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_reject.returncode, 0, msg=suite_script)
            self.assertIn("forbids", proc_reject.stderr)

        proc_eval_reject = subprocess.run(
            [
                sys.executable,
                os.path.join(root, "scripts", "eval_opensource_ckpts.py"),
                "--backend",
                "unimol_tools",
                "--cache",
                "data/m3d_pairs_cache",
                "--plans",
                "data/m3d_pairs_plans",
                "--finetune-epochs",
                "5",
                "--write-arm-dir",
                "/tmp/forbidden_ft",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc_eval_reject.returncode, 0)
        self.assertIn("forbidden across all benchmarks", proc_eval_reject.stderr)

        proc_ab = subprocess.run(
            ["bash", os.path.join(root, "scripts", "run_internal_ablations.sh")],
            cwd=root,
            env={**os.environ, "DRY_RUN": "1", "PYTHON_BIN": sys.executable},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_ab.returncode, 0, msg=proc_ab.stderr)
        self.assertIn("I4A_lock_nearest_basin", proc_ab.stdout)
        self.assertIn("I4C_surgery_frozen_axis", proc_ab.stdout)

    def test_m3d_goten_style_baseline_zoo_and_per_dataset_main_tables(self) -> None:
        # 1. Verify all 10 external baseline tracks build presets and auto-select dipole on mu
        parser = build_parser()
        for tr in ALL_EXTERNAL_BASELINE_TRACKS:
            cfg_b = build_preset_config(track=tr, preset="base")
            self.assertFalse(cfg_b.refine.enabled)
            self.assertEqual(cfg_b.refine.n_rounds, 0)
            args_tr = parser.parse_args(
                ["train", "--track", tr, "--preset", "smoke", "--cache", "c", "--plans", "p", "--target", "mu"]
            )
            resolved = _resolve_experiment_config(args_tr)
            if tr in ("painn", "et", "visnet", "schnet", "tensornet"):
                self.assertEqual(resolved.baseline.readout_mode, "dipole")
                self.assertFalse(resolved.train.standardize_targets)

        # 2. Verify m3d_rdkit_main manifest (76 items = 70 independent M3D trainings + 6 0-train evals) and DRY_RUN=1
        m3d_man = build_experiment_manifest(suite_mode="m3d_rdkit_main", budget_profile="paper")
        self.assertEqual(m3d_man["n_train_arms"], 70)
        self.assertEqual(m3d_man["n_eval_only_arms"], 6)
        self.assertEqual(m3d_man["n_total_arms"], 76)

        root = _repo_root()
        with tempfile.TemporaryDirectory() as tmp:
            proc_m3d = subprocess.run(
                ["bash", os.path.join(root, "scripts", "run_m3d_rdkit_suite.sh")],
                cwd=root,
                env={
                    **os.environ,
                    "DRY_RUN": "1",
                    "MODEL_TIER": "core",
                    "EXP_ROOT": tmp,
                    "PYTHON_BIN": sys.executable,
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_m3d.returncode, 0, msg=f"STDERR:\n{proc_m3d.stderr}\nSTDOUT:\n{proc_m3d.stdout}")
            self.assertTrue(os.path.isfile(os.path.join(tmp, "E0_painn_m3d_mu", "config.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "E0_visnet_m3d_gap", "config.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "E3_chemfix_gnn_m3d_scaffold_gap", "config.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "E1_chemfix_tf_m3d_scaffold_gap", "config.json")))

            # Verify Main Table II protocol: external 3D baselines train on DFT & eval on RDKit;
            # 2D gin_vn & our dual frameworks train on RDKit (+DFT supervision for ours) & eval on RDKit!
            for ext_3d_arm in ("E0_painn_m3d_mu", "E0_visnet_m3d_gap", "E0_vanilla_goten_m3d_gap", "E0_vanilla_demol_m3d_gap"):
                ext_cfg = ExperimentConfig.load(os.path.join(tmp, ext_3d_arm, "config.json"))
                self.assertEqual(ext_cfg.train.input_geom, "dft", msg=ext_3d_arm)
                self.assertEqual(ext_cfg.train.eval_input_geom, "rdkit", msg=ext_3d_arm)
                self.assertEqual(ext_cfg.train.effective_eval_input_geom, "rdkit", msg=ext_3d_arm)
            for rdk_arm in ("E0_gin_vn_m3d_gap", "E3_chemfix_gnn_m3d_scaffold_gap", "E1_chemfix_tf_m3d_scaffold_gap"):
                rdk_cfg = ExperimentConfig.load(os.path.join(tmp, rdk_arm, "config.json"))
                self.assertEqual(rdk_cfg.train.input_geom, "rdkit", msg=rdk_arm)
                self.assertEqual(rdk_cfg.train.effective_eval_input_geom, "rdkit", msg=rdk_arm)

            # Verify DeMol & ChemFix-Transformer on M3D match DeMol PCQM4Mv2 settings (linear decay, 10% warmup, 4 losses)
            for tf_arm in ("E0_vanilla_demol_m3d_gap", "E1_chemfix_tf_m3d_scaffold_gap"):
                tf_cfg = ExperimentConfig.load(os.path.join(tmp, tf_arm, "config.json"))
                self.assertEqual(tf_cfg.train.lr_schedule, "linear", msg=tf_arm)
                self.assertEqual(tf_cfg.train.warmup_steps, 30_000, msg=tf_arm)
                self.assertAlmostEqual(tf_cfg.train.lr, 2e-4, msg=tf_arm)
                self.assertAlmostEqual(tf_cfg.train.min_lr, 0.0, msg=tf_arm)
                self.assertAlmostEqual(tf_cfg.train.mask_ratio, 0.15, msg=tf_arm)
                self.assertAlmostEqual(tf_cfg.train.coord_noise, 0.1, msg=tf_arm)
                self.assertAlmostEqual(tf_cfg.loss.w_prop, 1.0, msg=tf_arm)
                self.assertAlmostEqual(tf_cfg.loss.w_mask, 1.0, msg=tf_arm)
                self.assertAlmostEqual(tf_cfg.loss.w_coord, 1.0, msg=tf_arm)
                self.assertAlmostEqual(tf_cfg.loss.w_bond, 1.0, msg=tf_arm)

            proc_qm9 = subprocess.run(
                ["bash", os.path.join(root, "scripts", "run_qm9_native_suite.sh")],
                cwd=root,
                env={
                    **os.environ,
                    "DRY_RUN": "1",
                    "MODEL_TIER": "core",
                    "TASKS_FILTER": "mu,gap,r2",
                    "EXP_ROOT": tmp,
                    "PYTHON_BIN": sys.executable,
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_qm9.returncode, 0, msg=f"STDERR:\n{proc_qm9.stderr}\nSTDOUT:\n{proc_qm9.stdout}")
            self.assertTrue(os.path.isfile(os.path.join(tmp, "E3_chemfix_gnn_qm9_r2", "config.json")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "E1_chemfix_tf_qm9_gap", "config.json")))

            # Verify Main Table III (QM9) matches Main Table II (M3D) protocol 1:1:
            # external 3D baselines train on DFT & eval on single-conformer RDKit;
            # 2D gin_vn & our dual frameworks train on RDKit (+DFT supervision) & eval on RDKit!
            for qm9_ext_arm in ("E0_painn_qm9_mu", "E0_visnet_qm9_gap", "E0_vanilla_goten_qm9_gap", "E0_vanilla_demol_qm9_gap"):
                q_ext_cfg = ExperimentConfig.load(os.path.join(tmp, qm9_ext_arm, "config.json"))
                self.assertEqual(q_ext_cfg.train.input_geom, "dft", msg=qm9_ext_arm)
                self.assertEqual(q_ext_cfg.train.eval_input_geom, "rdkit", msg=qm9_ext_arm)
                self.assertEqual(q_ext_cfg.train.effective_eval_input_geom, "rdkit", msg=qm9_ext_arm)
            for qm9_rdk_arm in ("E0_gin_vn_qm9_gap", "E3_chemfix_gnn_qm9_r2", "E1_chemfix_tf_qm9_gap"):
                q_rdk_cfg = ExperimentConfig.load(os.path.join(tmp, qm9_rdk_arm, "config.json"))
                self.assertEqual(q_rdk_cfg.train.input_geom, "rdkit", msg=qm9_rdk_arm)
                self.assertEqual(q_rdk_cfg.train.effective_eval_input_geom, "rdkit", msg=qm9_rdk_arm)
            for qm9_tf_arm in ("E0_vanilla_demol_qm9_gap", "E1_chemfix_tf_qm9_gap"):
                q_tf_cfg = ExperimentConfig.load(os.path.join(tmp, qm9_tf_arm, "config.json"))
                self.assertEqual(q_tf_cfg.train.lr_schedule, "linear", msg=qm9_tf_arm)
                self.assertEqual(q_tf_cfg.train.warmup_steps, 30_000, msg=qm9_tf_arm)

            # 3. Simulate completed M3D 5-column runs (external PaiNN: DFT-train -> RDKit-eval;
            # ours: RDKit-train + DFT supervision -> RDKit-eval) and check table2_molecule3d.md!
            from chemfix.reporting import summarize_experiment_suite

            for tr, role, nr, pfx, tr_geom, vals in (
                ("painn", "vanilla_baseline", 0, "E0", "dft", {"mu": 0.0310, "homo": 38.0, "lumo": 35.0, "gap": 52.0, "scaf": 158.0}),
                ("chemfix_gnn", "main", 3, "E3", "rdkit", {"mu": 0.0140, "homo": 16.0, "lumo": 16.5, "gap": 24.0, "scaf": 112.0}),
                ("chemfix_transformer", "main", 3, "E1", "rdkit", {"mu": 0.0155, "homo": 17.5, "lumo": 17.0, "gap": 26.0, "scaf": 115.0}),
            ):
                for tgt in ("mu", "homo", "lumo", "gap"):
                    adir = os.path.join(tmp, f"{pfx}_{tr}_m3d_{tgt}")
                    os.makedirs(adir, exist_ok=True)
                    c = build_preset_config(tr, "smoke")
                    c.train.input_geom = tr_geom
                    c.train.eval_input_geom = "rdkit"
                    c.refine.enabled = nr > 0
                    c.refine.n_rounds = nr
                    c.loss.target_indices = (TARGET_NAMES.index(tgt),)
                    pl = c.to_dict()
                    pl["suite_meta"] = {"role": role, "dataset": "m3d"}
                    with open(os.path.join(adir, "config.json"), "w", encoding="utf-8") as fh:
                        json.dump(pl, fh)
                    with open(os.path.join(adir, "final_metrics.json"), "w", encoding="utf-8") as fh:
                        json.dump(
                            {
                                "steps": 300000,
                                "input_geom": "rdkit",
                                "train_input_geom": tr_geom,
                                "eval_input_geom": "rdkit",
                                "splits": {"test": {"n": 1000, "loss": 0.1, "mae": {tgt: vals[tgt]}, "tau_err_deg_by_type": {"all": 18.5}}},
                            },
                            fh,
                        )
                sdir = os.path.join(tmp, f"{pfx}_{tr}_m3d_scaffold_gap")
                os.makedirs(sdir, exist_ok=True)
                cs = build_preset_config(tr, "smoke")
                cs.train.input_geom = tr_geom
                cs.train.eval_input_geom = "rdkit"
                cs.refine.enabled = nr > 0
                cs.refine.n_rounds = nr
                pls = cs.to_dict()
                pls["suite_meta"] = {"role": role, "dataset": "m3d_scaffold"}
                with open(os.path.join(sdir, "config.json"), "w", encoding="utf-8") as fh:
                    json.dump(pls, fh)
                with open(os.path.join(sdir, "final_metrics.json"), "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "steps": 300000,
                            "input_geom": "rdkit",
                            "train_input_geom": tr_geom,
                            "eval_input_geom": "rdkit",
                            "splits": {"test": {"n": 1000, "loss": 0.1, "mae": {"gap": vals["scaf"]}, "tau_err_deg_by_type": {"all": 21.0}}},
                        },
                        fh,
                    )

            # Also simulate completed QM9 runs (DFT-train -> RDKit-eval external baseline + our dual frameworks)
            for tr, role, nr, pfx, tr_geom, g_val in (
                ("painn", "vanilla_baseline", 0, "E0", "dft", 54.0),
                ("chemfix_gnn", "main", 3, "E3", "rdkit", 27.5),
                ("chemfix_transformer", "main", 3, "E1", "rdkit", 29.0),
            ):
                qdir = os.path.join(tmp, f"{pfx}_{tr}_qm9_gap")
                os.makedirs(qdir, exist_ok=True)
                cq = build_preset_config(tr, "smoke")
                cq.train.input_geom = tr_geom
                cq.train.eval_input_geom = "rdkit"
                cq.refine.enabled = nr > 0
                cq.refine.n_rounds = nr
                plq = cq.to_dict()
                plq["suite_meta"] = {"role": role, "dataset": "qm9"}
                with open(os.path.join(qdir, "config.json"), "w", encoding="utf-8") as fh:
                    json.dump(plq, fh)
                with open(os.path.join(qdir, "final_metrics.json"), "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "steps": 300000,
                            "input_geom": "rdkit",
                            "train_input_geom": tr_geom,
                            "eval_input_geom": "rdkit",
                            "splits": {"test": {"n": 1000, "loss": 0.1, "mae": {"gap": g_val}, "tau_err_deg_by_type": {"all": 16.0}}},
                        },
                        fh,
                    )

            rep = summarize_experiment_suite(tmp)
            for key_ds in ("pcq", "m3d", "qm9"):
                self.assertTrue(os.path.isfile(rep["per_dataset_tables"][key_ds]))
            with open(rep["per_dataset_tables"]["pcq"], encoding="utf-8") as fh:
                pcq_md = fh.read()
            self.assertNotIn("16选1 MMFF", pcq_md)
            with open(rep["per_dataset_tables"]["m3d"], encoding="utf-8") as fh:
                m3d_md = fh.read()
            self.assertIn("主表 II：Molecule3D 主实验表（GotenNet Table 2 样式", m3d_md)
            self.assertIn("理论上限分隔线：以上测试期使用了 DFT Oracle（不参与主表对比）", m3d_md)
            self.assertIn("PaiNN (DFT-Train, RDKit-Eval R=0)", m3d_md)
            self.assertIn("DFT 训练 → RDKit 单构象评测 (对齐 DeMol/PCQ，无 MMFF 筛选)", m3d_md)
            self.assertIn("**ChemFix-GNN (R=3, Ours)**", m3d_md)
            self.assertIn("**ChemFix-Transformer (R=3, Ours)**", m3d_md)
            self.assertIn("RDKit 单构象训练 (+DFT 几何监督) → RDKit 单构象闭环精修评测", m3d_md)
            self.assertNotIn("16选1 MMFF", m3d_md)
            self.assertIn("0.0133", m3d_md)  # exact GotenNet `std.` on (0.0140, 0.0160, 0.0165, 0.0240)
            with open(rep["per_dataset_tables"]["qm9"], encoding="utf-8") as fh:
                qm9_md = fh.read()
            self.assertIn("100% 原生模型从头训练验证 · 零微调 · 允许训练集 DFT · 评测期严禁给 DFT", qm9_md)
            self.assertIn("理论上限分隔线：以上测试期使用了 DFT Oracle（不参与主表对比）", qm9_md)
            self.assertIn("PaiNN (DFT-Train, RDKit-Eval R=0)", qm9_md)
            self.assertIn("DFT 训练 → RDKit 单构象评测 (对齐 DeMol/PCQ，无 MMFF 筛选)", qm9_md)
            self.assertIn("**ChemFix-GNN (R=3, Ours)**", qm9_md)
            self.assertIn("**ChemFix-Transformer (R=3, Ours)**", qm9_md)
            self.assertIn("RDKit 单构象训练 (+DFT 几何监督) → RDKit 单构象闭环精修评测", qm9_md)
            self.assertNotIn("16选1 MMFF", qm9_md)
            self.assertNotIn("GraphMVP", qm9_md)
            self.assertNotIn("3D-MGP", qm9_md)

    def test_dft_train_rdkit_eval_loader_zero_test_dft_leakage(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")

        from chemfix.cli.main import _write_synthetic_smoke_cache
        from chemfix.data.dataset import build_pairs_loaders

        with tempfile.TemporaryDirectory() as tmp:
            c_dir = os.path.join(tmp, "cache")
            p_dir = os.path.join(tmp, "plans")
            _write_synthetic_smoke_cache(c_dir, p_dir, n_mols=24)

            ds_rdk, _ = build_pairs_loaders(
                c_dir, p_dir, batch_size=4, input_geom="rdkit", eval_input_geom="rdkit"
            )
            ds_dft_to_rdk, _ = build_pairs_loaders(
                c_dir, p_dir, batch_size=4, input_geom="dft", eval_input_geom="rdkit"
            )
            ds_oracle, _ = build_pairs_loaders(
                c_dir, p_dir, batch_size=4, input_geom="dft"
            )
            try:
                # Train split receives exact DFT coordinates (differing from unrefined RDKit pos)
                np.testing.assert_allclose(ds_dft_to_rdk["train"][0]["pos"], ds_oracle["train"][0]["pos"])
                self.assertFalse(
                    np.allclose(ds_dft_to_rdk["train"][0]["pos"], ds_rdk["train"][0]["pos"]),
                    msg="DFT training geometry should differ from RDKit conformer",
                )
                # Val & Test splits strictly receive RDKit conformers (zero DFT leakage!)
                for sp_name in ("val", "test"):
                    item_eval = ds_dft_to_rdk[sp_name][0]
                    self.assertNotIn("pos_dft", item_eval)
                    np.testing.assert_allclose(item_eval["pos"], ds_rdk[sp_name][0]["pos"])
                    self.assertFalse(np.allclose(item_eval["pos"], ds_oracle[sp_name][0]["pos"]))
            finally:
                for grp in (ds_rdk, ds_dft_to_rdk, ds_oracle):
                    for d in grp.values():
                        d.close()

    def test_demol_pcq_parity_and_single_conformer_rdkit_protocol(self) -> None:
        import gzip

        from test_data_pipeline import _make_pentane_record
        from chemfix.data import VALID_RDKIT_CONFORMER_MODES, convert_pairs_to_cache

        root = _repo_root()
        pcq_cfg = ExperimentConfig.load(os.path.join(root, "configs", "chemfix_transformer_pcq.json"))
        m3d_cfg = ExperimentConfig.load(os.path.join(root, "configs", "chemfix_transformer_m3d.json"))

        # M3D Transformer / DeMol config must align 1:1 with DeMol PCQM4Mv2 recipe
        self.assertEqual(m3d_cfg.train.lr_schedule, pcq_cfg.train.lr_schedule)
        self.assertAlmostEqual(
            m3d_cfg.train.warmup_steps / m3d_cfg.train.total_steps,
            pcq_cfg.train.warmup_steps / pcq_cfg.train.total_steps,
        )
        self.assertAlmostEqual(m3d_cfg.train.lr, pcq_cfg.train.lr)
        self.assertAlmostEqual(m3d_cfg.train.min_lr, pcq_cfg.train.min_lr)
        self.assertAlmostEqual(m3d_cfg.train.mask_ratio, pcq_cfg.train.mask_ratio)
        self.assertAlmostEqual(m3d_cfg.train.coord_noise, pcq_cfg.train.coord_noise)
        self.assertAlmostEqual(m3d_cfg.loss.w_mask, pcq_cfg.loss.w_mask)
        self.assertAlmostEqual(m3d_cfg.loss.w_coord, pcq_cfg.loss.w_coord)
        self.assertAlmostEqual(m3d_cfg.loss.w_bond, pcq_cfg.loss.w_bond)
        self.assertEqual(m3d_cfg.train.eval_input_geom, "rdkit")

        # CLI defaults must forbid multi-conformer MMFF energy screening
        parser = build_parser()
        ssp_args = parser.parse_args(
            ["prepare-smiles-split", "--input", "in.csv", "--cache-out", "c", "--plans-out", "p"]
        )
        self.assertEqual(ssp_args.num_confs, 1)
        self.assertEqual(ssp_args.conformer_mode, "demol_single")

        self.assertEqual(VALID_RDKIT_CONFORMER_MODES, ("recorded", "demol_single", "etkdg_single"))
        conv_args = parser.parse_args(
            [
                "convert",
                "--pairs",
                "pairs.jsonl.gz",
                "--cache-out",
                "c",
                "--plans-out",
                "p",
                "--gap-unit",
                "ev",
            ]
        )
        self.assertEqual(conv_args.rdkit_conformer_mode, "demol_single")

        # All 6 framework configs and all 5 experiment manifests must forbid MMFF best-of-16 screening
        for fw in ("gnn", "transformer"):
            for ds in ("pcq", "m3d", "qm9"):
                c_ds = ExperimentConfig.load(os.path.join(root, "configs", f"chemfix_{fw}_{ds}.json"))
                self.assertEqual(c_ds.train.eval_input_geom, "rdkit", msg=f"chemfix_{fw}_{ds}.json")
        for mode_name in ("default", "main_all_tasks", "m3d_rdkit_main", "qm9_native_main", "gap_rdkit_sota"):
            m_res = build_experiment_manifest(suite_mode=mode_name, budget_profile="paper")
            self.assertNotIn("16选1 MMFF", m_res["markdown"], msg=mode_name)

        with tempfile.TemporaryDirectory() as tmp:
            pairs_gz = os.path.join(tmp, "m3d_sample.jsonl.gz")
            c_dir = os.path.join(tmp, "cache")
            p_dir = os.path.join(tmp, "plans")
            st_path = os.path.join(tmp, "stats.json")
            with gzip.open(pairs_gz, "wt", encoding="utf-8") as fh:
                for i in range(5):
                    fh.write(json.dumps(_make_pentane_record(i, 4.2 + 0.1 * i)) + "\n")
            stats = convert_pairs_to_cache(
                pairs_gz,
                c_dir,
                p_dir,
                gap_unit="ev",
                save_oracle_pos=True,
                rdkit_conformer_mode="demol_single",
                stats_out=st_path,
                allow_no_rdkit=True,
                verbose=False,
            )
            self.assertEqual(stats["rdkit_conformer_mode"], "demol_single")
            self.assertTrue(os.path.isfile(os.path.join(c_dir, "pos_dft.npy")))


if __name__ == "__main__":
    unittest.main()
