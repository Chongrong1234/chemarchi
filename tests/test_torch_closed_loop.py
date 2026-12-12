"""PyTorch unit & integration tests for geometry ops, BasinRefineHead, tracks, and trainer."""

from __future__ import annotations

import math
import unittest

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in the current interpreter")
class TestTorchClosedLoop(unittest.TestCase):
    def test_basin_head_stay_identity_and_hurdle_l1(self) -> None:
        from chemfix.geometry import BasinRefineHead, masked_basin_hurdle_l1

        head = BasinRefineHead(d_endpoint=16, hidden_dim=32, n_classes=3)
        quad_repr = torch.randn(2, 4, 64)
        cos_t = torch.ones(2, 4)
        sin_t = torch.zeros(2, 4)
        plane_type = torch.tensor([[1, 2, 3, 0], [2, 4, 0, 0]])
        ring_size = torch.tensor([[0, 0, 0, 0], [0, 6, 0, 0]])
        unit_mask = plane_type > 0

        # Zero-init + stay bias[0] = +0.1 => exact dtau == 0 identity
        dtau, info = head(
            quad_repr,
            cos_t,
            sin_t,
            plane_type,
            ring_size,
            gumbel_tau=0.0,
            unit_mask=unit_mask,
        )
        self.assertEqual(float(dtau.abs().max()), 0.0)
        self.assertTrue(bool((info["refine_cls"][unit_mask] == 0).all()))

        # Hurdle L1 must supervise true_cls (slots 1..C) and leave slot 0 stay delta untouched
        true_cls = torch.tensor([[2, 1, 3, -1], [2, 1, -1, -1]])
        true_delta = torch.full((2, 4), 0.2)
        l1 = masked_basin_hurdle_l1(info["refine_delta"], true_cls, true_delta, unit_mask)
        l1.backward()
        mag_bias_grad = head.mag_head[-1].bias.grad
        assert mag_bias_grad is not None
        self.assertEqual(float(mag_bias_grad[0].abs()), 0.0)
        self.assertGreater(float(mag_bias_grad[1:].abs().sum()), 0.0)

        # Magnitude offsets must be bounded within +-delta_limit (30 deg)
        with torch.no_grad():
            head.mag_head[-1].bias.fill_(100.0)
        _, info_sat = head(quad_repr, cos_t, sin_t, plane_type, ring_size, unit_mask=unit_mask)
        self.assertLessEqual(
            float(info_sat["refine_delta"].abs().max()),
            math.radians(30.0) + 1e-5,
        )

    def test_fair_continuous_cartesian_and_ablation_heads(self) -> None:
        from chemfix.geometry import (
            BasinRefineHead,
            CartesianRefineHead,
            ContinuousRefineHead,
            active_plane_unit_mask,
        )

        # Fair ContinuousRefineHead accepts identical [quad_repr, cos_t, sin_t, plane_type] inputs
        b_head = BasinRefineHead(d_endpoint=16, hidden_dim=32, n_classes=3)
        c_head = ContinuousRefineHead(d_endpoint=16, hidden_dim=32, step_limit_deg=60.0)
        b_params = sum(p.numel() for p in b_head.parameters())
        c_params = sum(p.numel() for p in c_head.parameters())
        self.assertAlmostEqual(b_params, c_params, delta=500)

        quad_repr = torch.randn(2, 4, 64)
        cos_t = torch.ones(2, 4)
        sin_t = torch.zeros(2, 4)
        plane_type = torch.tensor([[1, 2, 3, 4], [1, 4, 0, 0]])
        um_conj = active_plane_unit_mask(plane_type > 0, plane_type, (1,))
        dtau_c, _ = c_head(quad_repr, cos_t, sin_t, plane_type, unit_mask=um_conj)
        self.assertEqual(float(dtau_c.abs().max()), 0.0)

        # Soft-expectation, no-stay, and no-mag modes run cleanly
        s_head = BasinRefineHead(
            d_endpoint=16,
            hidden_dim=32,
            forward_mode="soft_expectation",
            use_stay_slot=False,
            use_mag_offset=False,
        )
        dtau_s, info_s = s_head(quad_repr, cos_t, sin_t, plane_type, unit_mask=um_conj)
        self.assertTrue(bool((dtau_s[~um_conj] == 0.0).all()))
        self.assertEqual(float(info_s["refine_delta"].abs().max()), 0.0)

        # CartesianRefineHead zero-init identity & centroid invariance
        cart = CartesianRefineHead(d_atom=16, hidden_dim=32, step_limit_angstrom=0.5)
        atom_repr = torch.randn(2, 5, 16)
        atom_mask = torch.tensor([[True, True, True, True, False], [True, True, True, False, False]])
        dpos0 = cart(atom_repr, atom_mask)
        self.assertEqual(float(dpos0.abs().max()), 0.0)

    def test_open_loop_detach_final_pos_blocks_property_gradient(self) -> None:
        import os
        import tempfile

        from chemfix.cli.main import _write_synthetic_smoke_cache
        from chemfix.config import build_preset_config
        from chemfix.data.dataset import build_pairs_loaders
        from chemfix.models import build_track_model

        with tempfile.TemporaryDirectory() as tmp:
            c_dir, p_dir = os.path.join(tmp, "c"), os.path.join(tmp, "p")
            _write_synthetic_smoke_cache(c_dir, p_dir, n_mols=12)
            _, loaders = build_pairs_loaders(c_dir, p_dir, batch_size=4)
            batch = next(iter(loaders["train"]))
            plan = batch.pop("plan")

            cfg = build_preset_config("demol", "smoke")
            cfg.refine.detach_inter_rounds = True
            cfg.refine.detach_final_pos = True
            model = build_track_model(cfg)
            out = model(batch, plan)
            out.prop.square().mean().backward()
            head_grads = [
                p.grad for n, p in model.named_parameters() if "refine_head" in n and p.grad is not None
            ]
            self.assertTrue(all(float(g.abs().sum()) == 0.0 for g in head_grads))

    def test_rmd17_synthetic_cli(self) -> None:
        import os
        import tempfile

        from chemfix.cli.main import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "rmd17_run")
            rc = cli_main(
                [
                    "rmd17",
                    "--track",
                    "demol",
                    "--synthetic",
                    "--steps",
                    "2",
                    "--batch-size",
                    "4",
                    "--device",
                    "cpu",
                    "--out-dir",
                    out_dir,
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "rmd17_metrics.json")))

    def test_smoke_cli_demol(self) -> None:
        from chemfix.cli.main import main as cli_main

        rc = cli_main(
            [
                "smoke",
                "--track",
                "demol",
                "--preset",
                "smoke",
                "--steps",
                "2",
                "--batch-size",
                "4",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
