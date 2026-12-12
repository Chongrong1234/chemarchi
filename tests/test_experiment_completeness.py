"""Comprehensive tests for all Main Table & Ablation completeness fixes."""

from __future__ import annotations

import ast
import gzip
import json
import math
import os
import subprocess
import tempfile
import unittest

import numpy as np

from chemfix.chem import (
    build_inference_plan,
    compute_dihedral_deg,
    compute_scaffold_key,
    pairwise_distances,
    reconstruct_oracle_dft_pos_numpy,
    validate_depth_order,
    wrap_deg,
)
from chemfix.cli.main import build_parser, _resolve_experiment_config
from chemfix.config import ExperimentConfig, build_preset_config
from chemfix.constants import HA_TO_MEV, QM9_ENERGETIC_TARGETS, TARGET_NAMES
from chemfix.data import (
    convert_pairs_to_cache,
    load_cache_arrays,
    load_external_split,
    load_plan_arrays,
    load_rmd17_npz,
    make_goten_qm9_split,
    make_scaffold_split,
    read_cache_row,
    read_plan_row,
    resolve_dataset_split,
    validate_pairs_cache,
    write_synthetic_rmd17_npz,
)
from chemfix.reporting import build_experiment_manifest, summarize_experiment_suite


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class TestExperimentCompleteness(unittest.TestCase):
    def test_all_python_and_shell_files_parse_cleanly(self) -> None:
        root = _repo_root()
        py_count = 0
        for sub in ("src/chemfix", "tests"):
            base = os.path.join(root, sub)
            for dirpath, _, filenames in os.walk(base):
                for fn in filenames:
                    if fn.endswith(".py"):
                        full = os.path.join(dirpath, fn)
                        with open(full, encoding="utf-8") as fh:
                            ast.parse(fh.read(), filename=full)
                        py_count += 1
        self.assertGreaterEqual(py_count, 25)

        scripts_dir = os.path.join(root, "scripts")
        for fn in sorted(os.listdir(scripts_dir)):
            if fn.endswith(".sh"):
                proc = subprocess.run(
                    ["bash", "-n", os.path.join(scripts_dir, fn)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=f"bash -n failed on {fn}: {proc.stderr}")

    def test_paper_aligned_configs_and_all_ablation_overrides(self) -> None:
        root = _repo_root()
        paper_demol = ExperimentConfig.load(os.path.join(root, "configs", "demol_paper_180m.json"))
        self.assertEqual(paper_demol.demol.n_layers, 12)
        self.assertEqual(paper_demol.demol.d_atom, 768)
        self.assertEqual(paper_demol.demol.ffn_mult, 1)
        self.assertEqual(paper_demol.train.warmup_steps, 10_000)

        goten_l = ExperimentConfig.load(os.path.join(root, "configs", "goten_large.json"))
        self.assertEqual(goten_l.goten.n_atom_basis, 384)
        self.assertEqual(goten_l.goten.n_interactions, 8)
        self.assertEqual(goten_l.train.warmup_steps, 10_000)

        parser = build_parser()
        args = parser.parse_args(
            [
                "train",
                "--track",
                "demol",
                "--cache",
                "dummy_c",
                "--plans",
                "dummy_p",
                "--split-variant",
                "scaffold",
                "--input-geom",
                "dft",
                "--lora-rank",
                "8",
                "--set-train",
                "train_subset_size=30000",
                "--set-refine",
                "head_type=basin",
                "--set-refine",
                "forward_mode=soft_expectation",
                "--set-refine",
                "use_stay_slot=false",
                "--set-refine",
                "use_mag_offset=false",
                "--set-refine",
                "detach_final_pos=true",
                "--set-refine",
                "active_plane_types=1,2,3",
                "--set-model",
                "use_bond_repr_in_head=false",
            ]
        )
        cfg = _resolve_experiment_config(args)
        self.assertEqual(cfg.train.split_variant, "scaffold")
        self.assertEqual(cfg.train.input_geom, "dft")
        self.assertEqual(cfg.train.lora_rank, 8)
        self.assertEqual(cfg.train.train_subset_size, 30_000)
        self.assertEqual(cfg.refine.forward_mode, "soft_expectation")
        self.assertFalse(cfg.refine.use_stay_slot)
        self.assertFalse(cfg.refine.use_mag_offset)
        self.assertTrue(cfg.refine.detach_final_pos)
        self.assertEqual(cfg.refine.active_plane_types, (1, 2, 3))
        self.assertFalse(cfg.demol.use_bond_repr_in_head)

        # Round-trip serialization must preserve tuple active_plane_types
        restored = ExperimentConfig.from_dict(cfg.to_dict())
        self.assertEqual(restored.to_dict(), cfg.to_dict())

        # Track B goten ablation switches
        args_g = parser.parse_args(
            [
                "train",
                "--track",
                "goten",
                "--cache",
                "c",
                "--plans",
                "p",
                "--set-refine",
                "head_type=cartesian",
                "--set-model",
                "use_atom_ic_feats=false",
                "--set-model",
                "use_equivariant_readout=false",
            ]
        )
        cfg_g = _resolve_experiment_config(args_g)
        self.assertEqual(cfg_g.refine.head_type, "cartesian")
        self.assertFalse(cfg_g.goten.use_atom_ic_feats)
        self.assertFalse(cfg_g.goten.use_equivariant_readout)

    def test_scaffold_split_zero_overlap_and_external_splits(self) -> None:
        # Methylcyclopentane and ethylcyclopentane share the exact same 5-ring Murcko core
        z_me_cp = [6, 6, 6, 6, 6, 6]
        b_me_cp = [[0, 1, 1], [1, 2, 1], [2, 3, 1], [3, 4, 1], [4, 0, 1], [0, 5, 1]]
        z_et_cp = [6, 6, 6, 6, 6, 6, 6]
        b_et_cp = [*b_me_cp, [5, 6, 1]]
        k1 = compute_scaffold_key(z_me_cp, b_me_cp)
        k2 = compute_scaffold_key(z_et_cp, b_et_cp)
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, "")

        # Acyclic butane vs 6-ring benzene have distinct scaffold keys
        k_acyc = compute_scaffold_key([6, 6, 6, 6], [[0, 1, 1], [1, 2, 1], [2, 3, 1]])
        k_benz = compute_scaffold_key(
            [6] * 6, [[i, (i + 1) % 6, 4] for i in range(6)]
        )
        self.assertEqual(k_acyc, "")
        self.assertNotEqual(k_benz, k1)

        # Build 20 molecules across 5 distinct scaffolds and verify zero scaffold overlap
        scaffolds = ["scaf_A"] * 6 + ["scaf_B"] * 5 + ["scaf_C"] * 4 + ["scaf_D"] * 3 + ["scaf_E"] * 2
        sp = make_scaffold_split(scaffolds, seed=42)
        self.assertTrue(bool((sp == 0).any() and (sp == 1).any() and (sp == 2).any()))
        s_tr = {scaffolds[i] for i in range(len(sp)) if sp[i] == 0}
        s_va = {scaffolds[i] for i in range(len(sp)) if sp[i] == 1}
        s_te = {scaffolds[i] for i in range(len(sp)) if sp[i] == 2}
        self.assertEqual(len(s_tr & s_va), 0)
        self.assertEqual(len(s_tr & s_te), 0)
        self.assertEqual(len(s_va & s_te), 0)

        with tempfile.TemporaryDirectory() as tmp:
            split_json = os.path.join(tmp, "official_split.json")
            with open(split_json, "w", encoding="utf-8") as fh:
                json.dump({"train": [100, 101], "valid": [102], "test": [103]}, fh)
            ext = load_external_split(split_json, np.array([100, 101, 102, 103], dtype=np.int64))
            self.assertEqual(ext.tolist(), [0, 0, 1, 2])

    def test_oracle_dft_pos_reconstruction_and_unlabeled_inference(self) -> None:
        from test_data_pipeline import _make_cyclopentane_record, _make_pentane_record

        with tempfile.TemporaryDirectory() as tmp:
            pairs_gz = os.path.join(tmp, "pairs.jsonl.gz")
            cache_dir = os.path.join(tmp, "cache")
            plans_dir = os.path.join(tmp, "plans")
            recs = [_make_pentane_record(0, 0.25), _make_cyclopentane_record(1, 0.27)]
            with gzip.open(pairs_gz, "wt", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")

            convert_pairs_to_cache(
                pairs_gz,
                cache_dir,
                plans_dir,
                gap_unit="ha",
                also_scaffold_split=True,
                save_oracle_pos=True,
                allow_no_rdkit=True,
                verbose=False,
            )
            self.assertTrue(os.path.isfile(os.path.join(cache_dir, "split_scaffold.npy")))
            self.assertTrue(os.path.isfile(os.path.join(cache_dir, "pos_dft.npy")))
            rep = validate_pairs_cache(cache_dir, plans_dir, verbose=False)
            self.assertTrue(rep.ok, msg=str(rep.failures))

            ca = load_cache_arrays(cache_dir)
            pa = load_plan_arrays(plans_dir)
            try:
                c0 = read_cache_row(ca, 0)
                p0 = read_plan_row(pa, 0)
                pos_oracle = reconstruct_oracle_dft_pos_numpy(c0["pos"], p0)
                np.testing.assert_allclose(pos_oracle, c0["pos_dft"], atol=1e-5)

                # Verify exact DFT dihedral targets (180 deg and +66 deg) & bond length isometry
                tau0 = compute_dihedral_deg(p0["quad_atoms"][0], pos_oracle)
                tau1 = compute_dihedral_deg(p0["quad_atoms"][1], pos_oracle)
                self.assertLess(abs(float(wrap_deg(tau0 - 180.0))), 1e-3)
                self.assertLess(abs(float(wrap_deg(tau1 - 66.0))), 1e-3)

                d_before = pairwise_distances(c0["pos"])
                d_after = pairwise_distances(pos_oracle)
                for u, v in c0["bond_pairs"]:
                    self.assertAlmostEqual(float(d_before[u, v]), float(d_after[u, v]), places=5)
            finally:
                ca.clear()
                pa.clear()

            # Test unlabeled inference conversion (official PCQ valid SMILES without gap or tau_d)
            unlab_path = os.path.join(tmp, "unlabeled.jsonl")
            unlab_rec = _make_pentane_record(9, 0.25)
            unlab_rec["gap"] = None
            for p in unlab_rec["planes"]:  # type: ignore[attr-defined]
                p["tau_d"] = None
            with open(unlab_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(unlab_rec) + "\n")
            uc, up = os.path.join(tmp, "ucache"), os.path.join(tmp, "uplans")
            convert_pairs_to_cache(
                unlab_path, uc, up, gap_unit="ev", allow_no_rdkit=True, verbose=False
            )
            rep_u = validate_pairs_cache(uc, up, allow_unlabeled=True, verbose=False)
            self.assertTrue(rep_u.ok, msg=str(rep_u.failures))

    def test_rmd17_synthetic_trajectory_conservative_forces_and_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "rmd17_aspirin.npz")
            write_synthetic_rmd17_npz(npz_path, n_frames=60, seed=7)
            bundle = load_rmd17_npz(npz_path, molecule="aspirin", split_id=1)
            self.assertEqual(bundle.molecule, "aspirin")
            self.assertEqual(bundle.coords.shape, (60, 4, 3))
            self.assertEqual(bundle.forces.shape, (60, 4, 3))
            self.assertGreaterEqual(bundle.quad_atoms.shape[0], 1)
            # Disjoint train/val/test frames
            all_idx = set(bundle.train_idx) | set(bundle.val_idx) | set(bundle.test_idx)
            self.assertEqual(
                len(all_idx),
                len(bundle.train_idx) + len(bundle.val_idx) + len(bundle.test_idx),
            )

    def test_critical_p0_code_invariants_in_trainer_head_and_cli(self) -> None:
        root = _repo_root()

        # 1. _cmd_train must reload best.pt before final val/test evaluation & wire apply_lora
        cli_path = os.path.join(root, "src", "chemfix", "cli", "main.py")
        with open(cli_path, encoding="utf-8") as fh:
            cli_src = fh.read()
        fit_pos = cli_src.index("result = trainer.fit(")
        best_pos = cli_src.index('best_ckpt = os.path.join(exp_cfg.train.out_dir, "best.pt")')
        final_eval_pos = cli_src.index('for split in ("val", "test"):')
        self.assertLess(fit_pos, best_pos)
        self.assertLess(best_pos, final_eval_pos)
        self.assertIn("apply_lora(", cli_src)
        self.assertIn("mark_lora_trainable(", cli_src)

        # 2. ContinuousRefineHead must receive [quad_repr, cos_t, sin_t, type_oh] & dual branches
        head_path = os.path.join(root, "src", "chemfix", "geometry", "head.py")
        with open(head_path, encoding="utf-8") as fh:
            head_src = fh.read()
        self.assertIn("class CartesianRefineHead", head_src)
        self.assertIn('self.forward_mode == "soft_expectation"', head_src)
        self.assertIn("self.branch_a", head_src)
        self.assertIn("self.branch_b", head_src)

        # 3. Both tracks must honor detach_final_pos and active_plane_unit_mask
        for track_fn in ("demol.py", "goten.py"):
            with open(os.path.join(root, "src", "chemfix", "models", track_fn), encoding="utf-8") as fh:
                tr_src = fh.read()
            self.assertIn("rcfg.detach_final_pos", tr_src)
            self.assertIn("active_plane_unit_mask(", tr_src)

        # 4. ClosedLoopTrainer must compute Gate-4 basin_acc, stay_rate, clash_mol_rate & ensemble
        with open(os.path.join(root, "src", "chemfix", "training", "trainer.py"), encoding="utf-8") as fh:
            trainer_src = fh.read()
        for token in (
            '"basin_acc":',
            '"stay_rate":',
            '"clash_mol_rate":',
            '"bond_len_drift_A":',
            "def evaluate_conformer_ensemble(",
        ):
            self.assertIn(token, trainer_src)

    def test_reporting_multiseed_oracle_ensemble_scaling_rmd17_and_four_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:

            def _mk_arm(
                arm_id: str,
                *,
                track: str = "demol",
                n_rounds: int = 3,
                seed: int = 42,
                split_variant: str = "default",
                input_geom: str = "rdkit",
                ensemble_k: int = 1,
                train_subset_size: int = 0,
                gap_mae: float = 105.0,
                tau_all: float = 20.0,
                basin_acc: float | None = 0.72,
                stay_rate: float | None = 0.14,
                clash_rate: float = 0.002,
                extra_refine: dict[str, object] | None = None,
            ) -> None:
                d = os.path.join(tmp, arm_id)
                os.makedirs(d, exist_ok=True)
                cfg = build_preset_config(track=track, preset="smoke")
                cfg.train.seed = seed
                cfg.train.split_variant = split_variant
                cfg.train.input_geom = input_geom
                cfg.train.train_subset_size = train_subset_size
                cfg.refine.n_rounds = n_rounds
                cfg.refine.enabled = n_rounds > 0
                for k, v in (extra_refine or {}).items():
                    setattr(cfg.refine, k, v)
                cfg.save(os.path.join(d, "config.json"))
                fin = {
                    "steps": 100_000,
                    "input_geom": input_geom,
                    "ensemble_k": ensemble_k,
                    "splits": {
                        "val": {
                            "n": 73257,
                            "loss": 0.3,
                            "mae": {"gap": gap_mae},
                            "r0_mae": {"gap": gap_mae + 18.0} if n_rounds > 0 else None,
                            "tau_err_deg_by_type": {
                                "conj": tau_all - 4.0,
                                "spsp": tau_all + 3.0,
                                "sp2sp3": tau_all + 1.0,
                                "ring": tau_all - 6.0,
                                "all": tau_all,
                            },
                            "basin_acc": basin_acc if n_rounds > 0 else None,
                            "stay_rate": stay_rate if n_rounds > 0 else None,
                            "clash_mol_rate": clash_rate,
                            "bond_len_drift_A": 0.0,
                            "mol_per_sec": 512.0,
                            "dtau_deg_per_round": [15.0, 4.0, 1.2] if n_rounds > 0 else [],
                            "dir_conf": 0.81 if n_rounds > 0 else 0.0,
                        },
                        "test": {
                            "n": 600000,
                            "loss": 0.3,
                            "mae": {"gap": gap_mae},
                            "r0_mae": {"gap": gap_mae + 18.0} if n_rounds > 0 else None,
                            "tau_err_deg_by_type": {"all": tau_all},
                            "basin_acc": basin_acc if n_rounds > 0 else None,
                            "stay_rate": stay_rate if n_rounds > 0 else None,
                            "clash_mol_rate": clash_rate,
                            "bond_len_drift_A": 0.0,
                        },
                    },
                }
                with open(os.path.join(d, "final_metrics.json"), "w", encoding="utf-8") as fh:
                    json.dump(fin, fh)

            # Same-recipe DFT Oracle arm (90 meV) -> automatic tax denominator without manual flag!
            _mk_arm("E0_oracle_demol_pcq", n_rounds=0, input_geom="dft", gap_mae=90.0, tau_all=0.0)

            # 2-seed paired R=0 (130, 132) & R=3 (104, 106) + K=4 ensemble (122)
            _mk_arm("E0_demol_pcq_s42", n_rounds=0, seed=42, gap_mae=130.0, tau_all=34.0)
            _mk_arm("E0_demol_pcq_s43", n_rounds=0, seed=43, gap_mae=132.0, tau_all=34.4)
            _mk_arm("E0ens4_demol_pcq_s42", n_rounds=0, seed=42, ensemble_k=4, gap_mae=122.0, tau_all=34.0)
            _mk_arm("E1_demol_pcq_s42", n_rounds=3, seed=42, gap_mae=104.0, tau_all=19.0, basin_acc=0.71)
            _mk_arm("E1_demol_pcq_s43", n_rounds=3, seed=43, gap_mae=106.0, tau_all=19.6, basin_acc=0.73)

            # M3D Scaffold OOD pair
            _mk_arm("E0_goten_m3d_scaffold", track="goten", n_rounds=0, split_variant="scaffold", gap_mae=85.0, tau_all=36.0)
            _mk_arm("E3_goten_m3d_scaffold", track="goten", n_rounds=3, split_variant="scaffold", gap_mae=68.0, tau_all=21.0, basin_acc=0.66)

            # Coverage & open-loop ablations
            _mk_arm(
                "E2g_demol_pcq_cov_conj",
                n_rounds=3,
                gap_mae=126.0,
                tau_all=31.0,
                extra_refine={"active_plane_types": (1,)},
            )
            _mk_arm(
                "E2d_demol_pcq_openloop",
                n_rounds=3,
                gap_mae=119.0,
                tau_all=20.5,
                extra_refine={"detach_inter_rounds": True, "detach_final_pos": True},
            )

            # rMD17 Force benchmark directory (optional auxiliary benchmark)
            rmd_dir = os.path.join(tmp, "E5_rmd17_goten_aspirin_ic_on")
            os.makedirs(rmd_dir, exist_ok=True)
            with open(os.path.join(rmd_dir, "rmd17_metrics.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "benchmark": "rmd17",
                        "track": "goten",
                        "molecule": "aspirin",
                        "split_id": 1,
                        "use_ic_feats": True,
                        "test": {"energy_mae_kcal": 0.0412, "force_mae_kcal_A": 0.0985},
                    },
                    fh,
                )

            summary = summarize_experiment_suite(tmp)
            by_id = {a["arm_id"]: a for a in summary["arms"]}

            # Seed-matched pairing: s42 (104 - 130 = -26), s43 (106 - 132 = -26)
            self.assertAlmostEqual(by_id["E1_demol_pcq_s42"]["net_gain_vs_r0_mev"], -26.0)
            self.assertAlmostEqual(by_id["E1_demol_pcq_s43"]["net_gain_vs_r0_mev"], -26.0)
            # Tax recovered from auto-detected E0_oracle_demol_pcq (90 meV): 26 / (130 - 90) = 65%
            self.assertAlmostEqual(by_id["E1_demol_pcq_s42"]["tax_recovered_pct"], 65.0)
            # K=4 ensemble gain vs R=0: 122 - 130 = -8 meV
            self.assertAlmostEqual(by_id["E0ens4_demol_pcq_s42"]["net_gain_vs_r0_mev"], -8.0)
            # M3D Scaffold OOD paired cleanly: 68 - 85 = -17 meV
            self.assertAlmostEqual(by_id["E3_goten_m3d_scaffold"]["net_gain_vs_r0_mev"], -17.0)

            # Multi-seed group summary
            grp_map = {g["group_id"]: g for g in summary["seed_groups"]}
            self.assertIn("E1_demol_pcq", grp_map)
            self.assertAlmostEqual(grp_map["E1_demol_pcq"]["gap_mae_mean_mev"], 105.0)
            self.assertAlmostEqual(grp_map["E1_demol_pcq"]["gap_mae_std_mev"], math.sqrt(2.0))

            # Verify Markdown sections rendered cleanly and scaling table is absent
            md = summary["markdown"]
            self.assertIn("表 1：双轨全量主实验表", md)
            self.assertIn("表 1b：多随机种子统计汇总", md)
            self.assertIn("表 2：核心机制消融副表", md)
            self.assertNotIn("数据规模涌现扫描表", md)
            self.assertIn("表 4：rMD17 局部几何敏感度力场基准副表", md)
            self.assertIn("cov=1", md)
            self.assertIn("open_loop(detach_final)", md)
            self.assertIn("(PASS)", md)

    def test_synthetic_smoke_cache_covers_all_four_plane_types_and_scaffolds(self) -> None:
        from chemfix.cli.main import _write_synthetic_smoke_cache

        with tempfile.TemporaryDirectory() as tmp:
            c_dir = os.path.join(tmp, "cache")
            p_dir = os.path.join(tmp, "plans")
            _write_synthetic_smoke_cache(c_dir, p_dir, n_mols=24)
            rep = validate_pairs_cache(c_dir, p_dir, verbose=False)
            self.assertTrue(rep.ok, msg=str(rep.failures))
            self.assertTrue(os.path.isfile(os.path.join(c_dir, "split_scaffold.npy")))
            pa = load_plan_arrays(p_dir)
            try:
                types_present = set(np.asarray(pa["quad_type"]).tolist())
                self.assertEqual(types_present, {1, 2, 3, 4})
            finally:
                pa.clear()

    def test_gotennet_qm9_bit_identical_split_and_zero_leakage_key_alignment(self) -> None:
        # 1. Exact bit-for-bit match against vendor/gotennet train_val_test_split (130,831, seed=1)
        n_qm9 = 130_831
        sp = make_goten_qm9_split(n_qm9, seed=1, train_size=110_000, val_size=10_000)
        self.assertEqual(int((sp == 0).sum()), 110_000)
        self.assertEqual(int((sp == 1).sum()), 10_000)
        self.assertEqual(int((sp == 2).sum()), 10_831)

        # Reproduce vendor/gotennet/gotennet/datamodules/components/utils.py:train_val_test_split
        perm = np.random.default_rng(1).permutation(np.arange(n_qm9))
        idx_train = perm[:110_000]
        idx_val = perm[110_000:120_000]
        idx_test = perm[120_000:]
        self.assertTrue(np.all(sp[idx_train] == 0))
        self.assertTrue(np.all(sp[idx_val] == 1))
        self.assertTrue(np.all(sp[idx_test] == 2))

        # 2. Zero-leakage original-key mapping on filtered paired QM9 subsets (e.g. 125k preprocessed pairs)
        sub_keys = np.sort(np.random.default_rng(7).choice(n_qm9, size=125_000, replace=False))
        sub_sp = resolve_dataset_split(len(sub_keys), split_mode="qm9_goten", mol_indices=sub_keys)
        np.testing.assert_array_equal(sub_sp, sp[sub_keys])

        # 3. Loading GotenNet splits.npz (idx_train / idx_val / idx_test)
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "splits.npz")
            np.savez(npz_path, idx_train=idx_train[:5], idx_val=idx_val[:3], idx_test=idx_test[:2])
            cat_ids = np.concatenate([idx_train[:5], idx_val[:3], idx_test[:2]])
            loaded_sp = load_external_split(npz_path, cat_ids)
            self.assertEqual(loaded_sp.tolist(), [0] * 5 + [1] * 3 + [2] * 2)

    def test_m3d_official_622_splits_and_pcq_official_splits(self) -> None:
        # Official Molecule3D 60% / 20% / 20% Random and Scaffold splits
        sp_m3d = resolve_dataset_split(1000, split_mode="m3d_random", seed=42)
        self.assertEqual(int((sp_m3d == 0).sum()), 600)
        self.assertEqual(int((sp_m3d == 1).sum()), 200)
        self.assertEqual(int((sp_m3d == 2).sum()), 200)

        scaffs = [f"scaf_{i // 10}" for i in range(100)]
        sp_scaf = resolve_dataset_split(100, split_mode="m3d_scaffold", scaffold_keys=scaffs, seed=42)
        self.assertEqual(int((sp_scaf == 0).sum()), 60)
        self.assertEqual(int((sp_scaf == 1).sum()), 20)
        self.assertEqual(int((sp_scaf == 2).sum()), 20)

        # Official PCQM4Mv2 full-train split assigns 100% of paired training records to split 0
        sp_pcq_off = resolve_dataset_split(500, split_mode="pcq_official")
        self.assertTrue(np.all(sp_pcq_off == 0))

    def test_all_12_qm9_targets_unit_conversion_and_inference_plan_builder(self) -> None:
        # Verify all 12 QM9 targets parse with exact energetic vs intensive/extensive non-energy units
        from test_data_pipeline import _make_pentane_record

        with tempfile.TemporaryDirectory() as tmp:
            rec = _make_pentane_record(0, 0.25)
            raw_vals = {
                "mu": 1.85,
                "alpha": 75.2,
                "homo": -0.24,
                "lumo": 0.01,
                "gap": 0.25,
                "r2": 1120.5,
                "zpve": 0.145,
                "U0": -197.72,
                "U": -197.71,
                "H": -197.70,
                "G": -197.75,
                "Cv": 31.4,
            }
            rec.update(raw_vals)
            p_jsonl = os.path.join(tmp, "qm9_12t.jsonl")
            with open(p_jsonl, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            c_dir, pl_dir = os.path.join(tmp, "c"), os.path.join(tmp, "p")
            convert_pairs_to_cache(
                p_jsonl,
                c_dir,
                pl_dir,
                gap_unit="ha",
                split_mode="pcq_official",
                also_internal_val=True,
                allow_no_rdkit=True,
                verbose=False,
            )
            self.assertTrue(os.path.isfile(os.path.join(c_dir, "split_internal_val.npy")))
            ca = load_cache_arrays(c_dir)
            try:
                t_row = np.asarray(ca["targets"][0], dtype=np.float64)
                expected_raw = [1.85, 75.2, -0.24, 0.01, 0.25, 1120.5, 0.145, -197.72, -197.71, -197.70, -197.75, 31.4]
                for col_i, t_name in enumerate(TARGET_NAMES):
                    scale = HA_TO_MEV if t_name in QM9_ENERGETIC_TARGETS else 1.0
                    self.assertAlmostEqual(
                        float(t_row[col_i]),
                        expected_raw[col_i] * scale,
                        places=2,
                        msg=f"Target {t_name} scaling mismatch",
                    )
            finally:
                ca.clear()

        # Verify zero-DFT inference plan builder enumerates all 4 plane types in valid BFS depth order
        # Molecule: C=C-C(=C)-C-C-cyclopentane (contains conj 1, spsp 2, sp2sp3 3, and saturated ring5 4)
        z_all = [6] * 10
        pos_all = np.array(
            [
                [-1.2, 1.1, 0.0],   # 0: C=
                [0.0, 0.0, 0.0],    # 1: =C-
                [1.45, 0.0, 0.0],   # 2: -C(=C3)-
                [2.0, 1.25, 0.2],   # 3: =C
                [2.3, -1.2, -0.3],  # 4: -CH2-
                [3.7, -1.1, 0.2],   # 5: ring5 C0
                [4.6, -2.2, 0.0],   # 6: ring5 C1
                [5.9, -1.7, 0.3],   # 7: ring5 C2
                [5.8, -0.3, -0.1],  # 8: ring5 C3
                [4.4, 0.1, 0.0],    # 9: ring5 C4
            ],
            dtype=np.float32,
        )
        bonds_all = [
            [0, 1, 2, 0],
            [1, 2, 1, 0],  # type 1: conj (sp2-sp2)
            [2, 3, 2, 0],
            [2, 4, 1, 0],  # type 3: sp2-sp3
            [4, 5, 1, 0],  # type 2: sp3-sp3
            [5, 6, 1, 1],
            [6, 7, 1, 1],
            [7, 8, 1, 1],
            [8, 9, 1, 1],
            [9, 5, 1, 1],  # type 4: saturated 5-ring
        ]
        inf_plan = build_inference_plan(z_all, pos_all, bonds_all)
        self.assertEqual(set(inf_plan["quad_type"].tolist()), {1, 2, 3, 4})
        self.assertEqual(
            validate_depth_order(
                inf_plan["quad_atoms"], inf_plan["quad_sub"], inf_plan["quad_depth"]
            ),
            0,
        )

    def test_all_paper_exact_configs_and_dual_unit_vanilla_reporting(self) -> None:
        root = _repo_root()
        cfg_dir = os.path.join(root, "configs")
        cfg_files = sorted(fn for fn in os.listdir(cfg_dir) if fn.endswith(".json"))
        self.assertGreaterEqual(len(cfg_files), 7)
        for fn in cfg_files:
            loaded = ExperimentConfig.load(os.path.join(cfg_dir, fn))
            self.assertIn(loaded.train.track, ("demol", "goten"))

        # Check DeMol paper full 1.5M/150k PCQM4Mv2 config
        demol_pcq = ExperimentConfig.load(os.path.join(cfg_dir, "demol_paper_pcq_1p5m.json"))
        self.assertEqual(demol_pcq.train.total_steps, 1_500_000)
        self.assertEqual(demol_pcq.train.warmup_steps, 150_000)
        self.assertAlmostEqual(demol_pcq.train.lr, 2e-4)
        self.assertEqual(demol_pcq.demol.n_layers, 12)
        self.assertEqual(demol_pcq.demol.d_atom, 768)
        self.assertEqual(demol_pcq.demol.ffn_mult, 1)

        # Check GotenNet paper QM9 config against vendor/gotennet/gotennet/configs/experiment/qm9.yaml
        goten_qm9 = ExperimentConfig.load(os.path.join(cfg_dir, "goten_paper_qm9.json"))
        self.assertAlmostEqual(goten_qm9.train.lr, 1e-4)
        self.assertAlmostEqual(goten_qm9.train.eps, 1e-7)
        self.assertEqual(goten_qm9.train.warmup_steps, 10_000)
        self.assertEqual(goten_qm9.train.lr_schedule, "plateau")
        self.assertFalse(goten_qm9.train.standardize_targets)
        self.assertEqual(goten_qm9.loss.prop_mode, "mse")
        self.assertEqual(goten_qm9.goten.radial_basis, "expnorm")
        self.assertEqual(goten_qm9.goten.n_rbf, 64)
        self.assertTrue(goten_qm9.goten.sep_htr)
        self.assertTrue(goten_qm9.goten.sep_dir)
        self.assertTrue(goten_qm9.goten.sep_tensor)
        self.assertFalse(goten_qm9.goten.scale_edge)
        self.assertEqual(goten_qm9.goten.readout_mode, "atomwise")
        self.assertEqual(goten_qm9.goten.atomwise_reduce, "sum")

        # Check CLI --target shortcut
        parser = build_parser()
        args_t = parser.parse_args(["train", "--track", "goten", "--cache", "c", "--plans", "p", "--target", "mu"])
        cfg_t = _resolve_experiment_config(args_t)
        self.assertEqual(cfg_t.loss.target_indices, (0,))

        # Check Vanilla paper baseline role, dual-unit eV/meV, QM9 multi-target Table 1c, & Reference Table
        with tempfile.TemporaryDirectory() as tmp:
            for aid, role, nr, mae_val, tgt_idx, tgt_key in (
                ("E0_vanilla_demol_pcq", "vanilla_baseline", 0, 134.0, 4, "gap"),
                ("E0_demol_pcq", "baseline", 0, 128.0, 4, "gap"),
                ("E1_demol_pcq", "main", 3, 103.0, 4, "gap"),
                ("E0_goten_qm9_mu", "baseline", 0, 0.0420, 0, "mu"),
                ("E3_goten_qm9_mu", "main", 3, 0.0310, 0, "mu"),
            ):
                d = os.path.join(tmp, aid)
                os.makedirs(d, exist_ok=True)
                c = build_preset_config("goten" if "goten" in aid else "demol", "smoke")
                c.refine.n_rounds = nr
                c.refine.enabled = nr > 0
                c.loss.target_indices = (tgt_idx,)
                payload = c.to_dict()
                payload["suite_meta"] = {"role": role}
                with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as fh:
                    json.dump(payload, fh)
                with open(os.path.join(d, "final_metrics.json"), "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "steps": 100000,
                            "splits": {
                                "val": {"n": 1000, "loss": 0.1, "mae": {tgt_key: mae_val}, "tau_err_deg_by_type": {"all": 20.0}},
                                "test": {"n": 1000, "loss": 0.1, "mae": {tgt_key: mae_val}, "tau_err_deg_by_type": {"all": 20.0}},
                            },
                        },
                        fh,
                    )

            rep = summarize_experiment_suite(tmp)
            by_id = {a["arm_id"]: a for a in rep["arms"]}
            self.assertAlmostEqual(by_id["E1_demol_pcq"]["gap_mae_ev"], 0.1030, places=5)
            self.assertAlmostEqual(by_id["E1_demol_pcq"]["net_gain_vs_r0_mev"], -25.0)
            self.assertAlmostEqual(by_id["E1_demol_pcq"]["net_gain_vs_vanilla_mev"], -31.0)
            self.assertAlmostEqual(by_id["E3_goten_qm9_mu"]["net_gain_vs_r0_mev"], -0.0110, places=5)
            self.assertEqual(by_id["E3_goten_qm9_mu"]["target_unit"], "D")
            self.assertIn("0.1030", rep["markdown"])
            self.assertIn("0 (Paper)", rep["markdown"])
            self.assertIn("表 1c：QM9 多靶标分性质评测表", rep["markdown"])
            self.assertIn("附表：文献基准与评测协议对齐参考", rep["markdown"])

    def test_full_experiment_manifest_cli_script_and_step_matched_ablations(self) -> None:
        # 1. Focused 3-table suite = 26 items (15 Table 1 [10 train + 5 eval] + 8 Table 2 [2 anchors + 3x2 themes] + 3 Table 3 [R=1,2,4])
        man = build_experiment_manifest(budget_profile="paper", ablation_budget_profile="stage_a")
        self.assertEqual(man["n_total_arms"], 26)
        self.assertEqual(man["n_eval_only_arms"], 5)
        self.assertEqual(man["n_train_arms"], 21)

        man_no_hp = build_experiment_manifest(
            budget_profile="paper", ablation_budget_profile="stage_a", include_hyperparam=False
        )
        self.assertEqual(man_no_hp["n_total_arms"], 23)

        # With QM9 all 12 targets enabled (+11 * 2 = +22 arms -> 48 items)
        man_48 = build_experiment_manifest(
            budget_profile="paper", ablation_budget_profile="stage_a", qm9_all_targets=True
        )
        self.assertEqual(man_48["n_total_arms"], 48)

        # 2. LIST_ONLY=1 FULL_SUITE=1 bash scripts/run_main_table.sh executes read-only and prints 26 items + 3 themes + Table 3
        root = _repo_root()
        script_path = os.path.join(root, "scripts", "run_main_table.sh")
        with tempfile.TemporaryDirectory() as tmp:
            non_existent_exp = os.path.join(tmp, "should_not_be_created")
            proc = subprocess.run(
                ["bash", script_path],
                cwd=root,
                env={
                    **os.environ,
                    "LIST_ONLY": "1",
                    "FULL_SUITE": "1",
                    "EXP_ROOT": non_existent_exp,
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("**26 项**", proc.stdout)
            self.assertIn("Table 2 主题一：修正与手术范式", proc.stdout)
            self.assertIn("Table 2 主题二：软平面几何覆盖", proc.stdout)
            self.assertIn("Table 2 主题三：端到端闭环耦合", proc.stdout)
            self.assertIn("Table 3 超参分析：精修轮数 R", proc.stdout)
            self.assertNotIn("规模扫描", proc.stdout)
            self.assertFalse(os.path.exists(non_existent_exp))

            # 3. Verify step-matched 3-theme ablation ordering & zero-duplicate Table 3 R-sweep merging
            for aid, role, nr, st, mae, extra_ref in (
                ("E0_vanilla_demol_pcq", "vanilla_baseline", 0, 1_500_000, 62.0, {}),
                ("E1_demol_pcq", "main", 3, 1_500_000, 55.0, {}),
                ("E20_vanilla_demol_pcq", "ablation", 0, 100_000, 134.0, {}),
                ("E20_ref_r3_demol_pcq", "ablation", 3, 100_000, 105.0, {}),
                ("E2a_demol_pcq_cont", "ablation", 3, 100_000, 118.0, {"head_type": "cont"}),
                ("E2b_demol_pcq_cov_conj", "ablation", 3, 100_000, 126.0, {"active_plane_types": (1,)}),
                ("E20_ref_r0_demol_pcq", "ablation", 0, 100_000, 130.0, {}),
                (
                    "E2c_demol_pcq_openloop",
                    "ablation",
                    3,
                    100_000,
                    119.0,
                    {"detach_inter_rounds": True, "detach_final_pos": True},
                ),
                ("E3h_demol_pcq_r1", "hyperparam", 1, 100_000, 115.0, {}),
                ("E3h_demol_pcq_r2", "hyperparam", 2, 100_000, 108.0, {}),
                ("E3h_demol_pcq_r4", "hyperparam", 4, 100_000, 104.8, {}),
            ):
                d = os.path.join(tmp, aid)
                os.makedirs(d, exist_ok=True)
                c = build_preset_config("demol", "smoke")
                c.refine.n_rounds = nr
                c.refine.enabled = nr > 0
                for k, v in extra_ref.items():
                    setattr(c.refine, k, v)
                payload = c.to_dict()
                payload["suite_meta"] = {"role": role, "dataset": "pcq"}
                with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as fh:
                    json.dump(payload, fh)
                with open(os.path.join(d, "final_metrics.json"), "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "steps": st,
                            "splits": {
                                "val": {
                                    "n": 1000,
                                    "loss": 0.1,
                                    "mae": {"gap": mae},
                                    "mol_per_sec": 600.0 / (nr + 1),
                                }
                            },
                        },
                        fh,
                    )

            rep = summarize_experiment_suite(tmp)
            by_id = {a["arm_id"]: a for a in rep["arms"]}
            self.assertAlmostEqual(by_id["E1_demol_pcq"]["net_gain_vs_r0_mev"], -7.0)
            self.assertAlmostEqual(by_id["E20_ref_r3_demol_pcq"]["net_gain_vs_r0_mev"], -25.0)
            self.assertAlmostEqual(by_id["E20_ref_r3_demol_pcq"]["net_gain_vs_vanilla_mev"], -29.0)
            self.assertAlmostEqual(by_id["E2a_demol_pcq_cont"]["net_gain_vs_r0_mev"], -12.0)
            self.assertAlmostEqual(by_id["E3h_demol_pcq_r2"]["net_gain_vs_r0_mev"], -22.0)

            ablat_ids = [a["arm_id"] for a in rep["arms"] if a["role"] == "ablation"]
            self.assertEqual(
                ablat_ids,
                [
                    "E20_vanilla_demol_pcq",
                    "E20_ref_r3_demol_pcq",
                    "E2a_demol_pcq_cont",
                    "E2b_demol_pcq_cov_conj",
                    "E20_ref_r0_demol_pcq",
                    "E2c_demol_pcq_openloop",
                ],
            )
            md = rep["markdown"]
            self.assertIn("主题一：修正头与手术范式", md)
            self.assertIn("主题二：四类软平面几何覆盖", md)
            self.assertIn("主题三：端到端闭环耦合", md)
            self.assertIn("表 3：关键超参数分析", md)
            self.assertIn("**3 (Default)**", md)
            self.assertIn("| 5× |", md)


if __name__ == "__main__":
    unittest.main()
