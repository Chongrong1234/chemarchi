"""Unit and integration tests for automated Main Table reporting and data-prep scripts."""

from __future__ import annotations

import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest

from chemfix.chem.dihedral import compute_dihedral_deg
from chemfix.cli.main import main as cli_main
from chemfix.config import build_preset_config
from chemfix.reporting import summarize_experiment_suite


def _write_mock_arm(
    exp_root: str,
    arm_id: str,
    *,
    track: str,
    n_rounds: int,
    head_type: str = "basin",
    w_clash: float = 0.05,
    steps: int = 100_000,
    split: str = "val",
    gap_mae: float = 110.0,
    r0_gap_mae: float | None = 124.0,
    tau_err: dict[str, float] | None = None,
    dtau_rounds: list[float] | None = None,
    dir_conf: float = 0.78,
    in_progress_only: bool = False,
) -> str:
    run_dir = os.path.join(exp_root, arm_id)
    os.makedirs(run_dir, exist_ok=True)
    cfg = build_preset_config(track=track, preset="smoke")
    cfg.refine.n_rounds = n_rounds
    cfg.refine.enabled = n_rounds > 0
    cfg.refine.head_type = head_type
    cfg.loss.w_clash = w_clash
    cfg.train.total_steps = steps
    cfg.save(os.path.join(run_dir, "config.json"))

    metrics_payload = {
        "steps": steps,
        "status": "in_progress" if in_progress_only else "completed",
        "splits": {
            split: {
                "n": 5000,
                "loss": 0.42,
                "mae": {"gap": gap_mae},
                "r0_mae": ({"gap": r0_gap_mae} if (n_rounds > 0 and r0_gap_mae is not None) else None),
                "dtau_deg_per_round": dtau_rounds or ([14.2, 4.1, 1.3] if n_rounds > 0 else []),
                "dir_conf": dir_conf if n_rounds > 0 else 0.0,
                "tau_err_deg_by_type": tau_err
                or {
                    "conj": 18.0,
                    "spsp": 26.0,
                    "sp2sp3": 21.0,
                    "ring": 12.0,
                    "all": 22.0,
                },
            }
        },
    }
    fname = "progress_metrics.json" if in_progress_only else "final_metrics.json"
    with open(os.path.join(run_dir, fname), "w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)
    return run_dir


class ReportingAndPipelineTests(unittest.TestCase):
    def test_summarize_main_and_ablation_tables_and_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Track A x PCQ: R=0 baseline (130 meV, tau_all=34 deg) vs R=3 main (105 meV, tau_all=20 deg)
            _write_mock_arm(
                tmp,
                "E0_demol_pcq",
                track="demol",
                n_rounds=0,
                gap_mae=130.0,
                r0_gap_mae=None,
                tau_err={"conj": 29.0, "spsp": 38.0, "sp2sp3": 33.0, "ring": 19.0, "all": 34.0},
            )
            _write_mock_arm(
                tmp,
                "E1_demol_pcq",
                track="demol",
                n_rounds=3,
                gap_mae=105.0,
                r0_gap_mae=126.0,
                tau_err={"conj": 15.0, "spsp": 23.0, "sp2sp3": 20.0, "ring": 11.0, "all": 20.0},
            )
            # Ablations on Track A x PCQ
            _write_mock_arm(
                tmp,
                "E2a_demol_pcq_cont",
                track="demol",
                n_rounds=3,
                head_type="cont",
                gap_mae=118.0,
                r0_gap_mae=127.0,
                tau_err={"conj": 22.0, "spsp": 31.0, "sp2sp3": 27.0, "ring": 15.0, "all": 28.0},
            )
            _write_mock_arm(
                tmp,
                "E2c_demol_pcq_noclash",
                track="demol",
                n_rounds=3,
                w_clash=0.0,
                gap_mae=109.5,
                r0_gap_mae=126.5,
            )

            # Track B x M3D: Representation-dominated case (geometry improves, gap invariant)
            _write_mock_arm(
                tmp,
                "E0_goten_m3d",
                track="goten",
                n_rounds=0,
                split="test",
                gap_mae=60.0,
                r0_gap_mae=None,
                tau_err={"all": 32.0},
            )
            _write_mock_arm(
                tmp,
                "E3_goten_m3d",
                track="goten",
                n_rounds=3,
                split="test",
                gap_mae=59.9,
                r0_gap_mae=60.1,
                tau_err={"all": 19.5},
            )

            # Live in-progress arm (only progress_metrics.json exists so far)
            _write_mock_arm(
                tmp,
                "E1_demol_qm9",
                track="demol",
                n_rounds=3,
                steps=12_000,
                split="test",
                gap_mae=48.0,
                r0_gap_mae=55.0,
                in_progress_only=True,
            )

            summary = summarize_experiment_suite(
                tmp,
                oracle_mae_overrides={"pcq": 90.0, "goten:m3d": 10.0},
            )
            self.assertEqual(summary["n_completed_arms"], 7)

            by_id = {a["arm_id"]: a for a in summary["arms"]}
            e1 = by_id["E1_demol_pcq"]
            self.assertAlmostEqual(e1["net_gain_vs_r0_mev"], -25.0)
            self.assertAlmostEqual(e1["self_gain_mev"], -21.0)
            # Conformational tax = 130 - 90 = 40 meV; recovered = 25 / 40 = 62.5%
            self.assertAlmostEqual(e1["tax_recovered_pct"], 62.5)
            self.assertAlmostEqual(e1["net_tau_all_gain_deg"], -14.0)

            in_prog = by_id["E1_demol_qm9"]
            self.assertEqual(in_prog["status"], "in_progress")
            self.assertIn("[进行中]", in_prog["notes"])

            verdict_map = {(v["track"], v["dataset"]): v["verdict"] for v in summary["verdicts"]}
            self.assertIn("路线成立", verdict_map[("demol", "pcq")])
            self.assertIn("表示侧主导", verdict_map[("goten", "m3d")])
            self.assertIn("待 R=0 对照臂完成", verdict_map[("demol", "qm9")])

            # Verify Markdown & CSV outputs on disk
            self.assertTrue(os.path.isfile(summary["markdown_path"]))
            self.assertTrue(os.path.isfile(summary["csv_path"]))
            self.assertIn("表 1：双轨全量主实验表", summary["markdown"])
            self.assertIn("表 2：核心机制消融副表", summary["markdown"])
            self.assertIn("12000*", summary["markdown"])

            with open(summary["csv_path"], encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 7)

            # Verify `chemfix summarize` CLI subcommand returns 0
            rc = cli_main(["summarize", "--exp-root", tmp, "--oracle-mae", "pcq=90.0"])
            self.assertEqual(rc, 0)

    def test_prepare_all_data_script_merges_m3d_shards_and_validates(self) -> None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        script_path = os.path.join(repo_root, "scripts", "prepare_all_data.sh")

        with tempfile.TemporaryDirectory() as tmp:
            m3d_dir = os.path.join(tmp, "m3d_pairs")
            os.makedirs(m3d_dir, exist_ok=True)

            # Write two synthetic gzip shards train0.jsonl.gz and train1.jsonl.gz
            for shard_idx in range(2):
                shard_path = os.path.join(m3d_dir, f"train{shard_idx}.jsonl.gz")
                lines = []
                for j in range(6):
                    mol_idx = shard_idx * 6 + j
                    pos = [
                        [0.0, 1.4, 0.0],
                        [0.0, 0.0, 0.0],
                        [1.5, 0.0, 0.0],
                        [1.9, 1.1, 0.5],
                    ]
                    tau_tr = compute_dihedral_deg((0, 1, 2, 3), pos)  # type: ignore[arg-type]
                    rec = {
                        "key": mol_idx,
                        "z": [6, 6, 6, 6],
                        "pos": pos,
                        "bonds": [[0, 1, 1, 0], [1, 2, 1, 0], [2, 3, 1, 0]],
                        "gap": 4.5 + 0.1 * mol_idx,
                        "planes": [
                            {
                                "type": 2,
                                "u": 1,
                                "v": 2,
                                "side": [3],
                                "depth": 1,
                                "order": 0,
                                "ring_size": 0,
                                "tau_r": -float(tau_tr),
                                "tau_d": -180.0,
                            }
                        ],
                    }
                    lines.append(json.dumps(rec))
                with gzip.open(shard_path, "wt", encoding="utf-8") as gz:
                    gz.write("\n".join(lines) + "\n")

            env = {
                **os.environ,
                "DATA_ROOT": tmp,
                "DATASETS": "m3d",
                "WORKERS": "1",
                "AUTO_DOWNLOAD": "0",
                "ALLOW_NO_RDKIT": "1",
                "PYTHON_BIN": sys.executable,
            }
            proc = subprocess.run(
                ["bash", script_path],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertTrue(os.path.isfile(os.path.join(tmp, "m3d_pairs", "train.jsonl.gz")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "m3d_pairs_cache", "index.npy")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "m3d_pairs_plans", "quad_atoms.npy")))

            # Second invocation must hit idempotent [SKIP] fast path
            proc2 = subprocess.run(
                ["bash", script_path],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0)
            self.assertIn("[SKIP] m3d", proc2.stdout)


if __name__ == "__main__":
    unittest.main()
