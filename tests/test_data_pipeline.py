"""End-to-end tests for pairs JSONL conversion, cache validation, calibration, and CLI."""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import unittest

import numpy as np

from chemfix.chem.dihedral import compute_dihedral_deg
from chemfix.cli.main import main as cli_main
from chemfix.constants import HA_TO_MEV
from chemfix.data import (
    audit_anchor_distance_vs_tau,
    calibrate_basins_from_jsonl,
    calibrate_basins_from_plans,
    convert_pairs_to_cache,
    load_cache_arrays,
    load_plan_arrays,
    validate_pairs_cache,
)


def _make_pentane_record(key: int, gap_ha: float) -> dict[str, object]:
    """Build a 5-carbon chain with 2 nested rotatable bonds + 1 degenerate plane."""
    pos = np.array(
        [
            [0.0, 1.4, 0.0],
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [2.05, 1.32, 0.45],
            [3.52, 1.35, 0.90],
        ],
        dtype=np.float64,
    )
    tau_0123 = compute_dihedral_deg((0, 1, 2, 3), pos)
    tau_1234 = compute_dihedral_deg((1, 2, 3, 4), pos)

    # Deliberately list outer plane first (order=1) and inner plane second (order=0)
    # to test topological sorting by `order` in convert_pairs_to_cache!
    planes = [
        {
            "type": 2,
            "u": 2,
            "v": 3,
            "side": [4],
            "depth": 2,
            "order": 1,
            "ring_size": 0,
            "tau_r": -tau_1234,
            "tau_d": -66.0,
        },
        {
            "type": 1,
            "u": 1,
            "v": 2,
            "side": [3, 4],
            "depth": 1,
            "order": 0,
            "ring_size": 0,
            "tau_r": -tau_0123,
            "tau_d": -180.0,
        },
    ]
    return {
        "key": key,
        "z": [6, 6, 6, 6, 6],
        "pos": pos.tolist(),
        "bonds": [[0, 1, 2, 0], [1, 2, 1, 0], [2, 3, 1, 0], [3, 4, 1, 0]],
        "gap": gap_ha,
        "planes": planes,
    }


def _make_cyclopentane_record(key: int, gap_ha: float) -> dict[str, object]:
    """Build a puckered 5-membered saturated ring record (plane type 4)."""
    pos = np.array(
        [
            [0.00, 0.00, 0.00],
            [1.52, 0.00, 0.25],
            [2.00, 1.42, -0.10],
            [0.76, 2.30, 0.00],
            [-0.48, 1.42, -0.15],
        ],
        dtype=np.float64,
    )
    # Virtual diagonal axis u=0, v=2; ring (0, 1, 2, 3, 4) -> prev=1, next=3; side=[1]
    # Because side contains prev=1 (not next=3), converter flips quad to (3, 2, 0, 1)!
    tau_flipped = compute_dihedral_deg((3, 2, 0, 1), pos)
    return {
        "key": key,
        "z": [6, 6, 6, 6, 6],
        "pos": pos.tolist(),
        "bonds": [[0, 1, 1, 1], [1, 2, 1, 1], [2, 3, 1, 1], [3, 4, 1, 1], [4, 0, 1, 1]],
        "gap": gap_ha,
        "planes": [
            {
                "type": 4,
                "u": 0,
                "v": 2,
                "side": [1],
                "depth": 1,
                "order": 0,
                "ring_size": 5,
                "tau_r": -tau_flipped,
                "tau_d": -25.0,
            }
        ],
    }


class TestDataPipeline(unittest.TestCase):
    def test_convert_validate_calibrate_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pairs_gz = os.path.join(tmp, "train.jsonl.gz")
            cache_dir = os.path.join(tmp, "cache")
            plans_dir = os.path.join(tmp, "plans")
            calib_out = os.path.join(tmp, "calib.json")

            recs = [
                _make_pentane_record(100, 0.25),
                _make_cyclopentane_record(101, 0.28),
            ]
            with gzip.open(pairs_gz, "wt", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")

            stats = convert_pairs_to_cache(
                pairs_gz,
                cache_dir,
                plans_dir,
                gap_unit="ha",
                allow_no_rdkit=True,
                verbose=False,
            )
            self.assertEqual(stats["n_in"], 2)
            self.assertEqual(stats["n_out"], 2)
            self.assertEqual(stats["counters"]["tau_mismatch"], 0)

            report = validate_pairs_cache(cache_dir, plans_dir, verbose=False)
            self.assertTrue(report.ok, msg=f"Validation failed: {report.failures}")
            self.assertEqual(report.n_molecules, 2)
            self.assertEqual(report.n_planes, 3)
            self.assertEqual(report.depth_violations, 0)
            self.assertAlmostEqual(report.gap_mean_mev, 0.265 * HA_TO_MEV, delta=2.0)

            ca = load_cache_arrays(cache_dir)
            pa = load_plan_arrays(plans_dir)
            try:
                # Verify 1-based basin labels (never 0)
                basins = np.asarray(pa["quad_basin"])
                self.assertTrue(bool((basins >= 1).all()))
                # Verify execution order sorting placed depth=1 before depth=2
                depths_mol0 = np.asarray(pa["quad_depth"][:2])
                self.assertEqual(depths_mol0.tolist(), [1, 2])
            finally:
                ca.clear()
                pa.clear()

            cal_plans = calibrate_basins_from_plans(plans_dir, out_path=calib_out, verbose=False)
            self.assertEqual(cal_plans["total_planes"], 3)
            self.assertTrue(os.path.exists(calib_out))

            cal_jsonl = calibrate_basins_from_jsonl(pairs_gz)
            self.assertEqual(cal_jsonl["conj"]["n"], 1)
            self.assertEqual(cal_jsonl["spsp"]["n"], 1)
            self.assertEqual(cal_jsonl["ring"]["5"]["n"], 1)

            anc = audit_anchor_distance_vs_tau(cache_dir, plans_dir, verbose=False)
            self.assertEqual(anc["conj"]["n"], 1)

            # Verify CLI subcommands end-to-end
            rc_val = cli_main(["validate", "--cache", cache_dir, "--plans", plans_dir])
            self.assertEqual(rc_val, 0)
            rc_cal = cli_main(["calibrate", "--plans", plans_dir])
            self.assertEqual(rc_cal, 0)


if __name__ == "__main__":
    unittest.main()
