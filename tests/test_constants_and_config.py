"""Unit tests for zero-torch constants, vocabularies, and strongly-typed configs."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

from chemfix.config import (
    ExperimentConfig,
    apply_overrides,
    build_preset_config,
    parse_kv_pairs,
)
from chemfix.constants import (
    ATOM_FIELD_SIZES,
    BASIN_CENTERS_DEG,
    BOND_FIELD_SIZES,
    CACHE_ARRAYS,
    GAP_TARGET_INDEX,
    HA_TO_MEV,
    N_TARGETS,
    PLAN_ARRAYS,
    PLANE_CONJ,
    PLANE_SP2SP3,
    PLANE_SPSP,
    RING_PUCKER_CENTERS_DEG,
)


class TestConstantsAndConfig(unittest.TestCase):
    def test_calibrated_basin_centers(self) -> None:
        # Verify 21M-plane DFT calibrated centers (conj {0, 180}, not {0, 90} barrier)
        self.assertEqual(BASIN_CENTERS_DEG[PLANE_CONJ], (0.0, 180.0))
        self.assertEqual(BASIN_CENTERS_DEG[PLANE_SPSP], (180.0, 66.0, -66.0))
        self.assertEqual(BASIN_CENTERS_DEG[PLANE_SP2SP3], (180.0, 73.0, -73.0))
        self.assertEqual(RING_PUCKER_CENTERS_DEG, {4: 20.0, 5: 25.0, 6: 44.0, 7: 47.0})

    def test_schema_invariants(self) -> None:
        self.assertAlmostEqual(HA_TO_MEV, 27211.386245988, places=6)
        self.assertEqual(N_TARGETS, 12)
        self.assertEqual(GAP_TARGET_INDEX, 4)
        self.assertEqual(len(ATOM_FIELD_SIZES), 7)
        self.assertEqual(len(BOND_FIELD_SIZES), 5)
        self.assertEqual(len(CACHE_ARRAYS), 17)
        self.assertEqual(len(PLAN_ARRAYS), 10)

    def test_zero_torch_import_boundary(self) -> None:
        # Ensure importing chemfix core, chem, data, and CLI does not eagerly import torch
        was_loaded = "torch" in sys.modules
        import chemfix
        import chemfix.chem
        import chemfix.cli.main
        import chemfix.data  # noqa: F401

        if not was_loaded:
            self.assertNotIn("torch", sys.modules)

    def test_config_presets_serialization_and_overrides(self) -> None:
        cfg = build_preset_config(track="demol", preset="production")
        self.assertEqual(cfg.demol.n_layers, 12)
        self.assertEqual(cfg.demol.d_atom, 768)
        self.assertEqual(cfg.demol.ffn_mult, 4)

        kv = parse_kv_pairs(["lr=1e-4", "batch_size=16", "amp=none"])
        cfg.train = apply_overrides(cfg.train, kv)
        self.assertAlmostEqual(cfg.train.lr, 1e-4)
        self.assertEqual(cfg.train.batch_size, 16)
        self.assertEqual(cfg.train.amp, "none")

        cfg.loss = apply_overrides(cfg.loss, parse_kv_pairs(["target_indices=2,3,4"]))
        self.assertEqual(cfg.loss.target_indices, (2, 3, 4))
        self.assertEqual(cfg.loss.target_weights, (1.0, 1.0, 1.0))

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            cfg.save(path)
            restored = ExperimentConfig.load(path)
            self.assertEqual(restored.to_dict(), cfg.to_dict())

    def test_bundled_json_configs_load_cleanly(self) -> None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        demol_cfg = ExperimentConfig.load(os.path.join(repo_root, "configs", "demol_12L_d768.json"))
        goten_cfg = ExperimentConfig.load(os.path.join(repo_root, "configs", "goten_base.json"))
        self.assertEqual(demol_cfg.train.track, "demol")
        self.assertEqual(goten_cfg.train.track, "goten")

    def test_invalid_override_raises(self) -> None:
        cfg = build_preset_config("demol", "smoke")
        with self.assertRaises(KeyError):
            apply_overrides(cfg.train, {"non_existent_field": "1"})
        with self.assertRaises(ValueError):
            parse_kv_pairs(["invalid_entry"])


if __name__ == "__main__":
    unittest.main()
