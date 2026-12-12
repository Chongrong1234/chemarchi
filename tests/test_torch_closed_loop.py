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
