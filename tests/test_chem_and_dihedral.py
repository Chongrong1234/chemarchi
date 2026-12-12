"""Unit tests for pure-NumPy molecular graph algorithms and dihedral geometry."""

from __future__ import annotations

import math
import unittest

import numpy as np

from chemfix.chem import (
    adjacency_from_pairs,
    assign_basin_label,
    compute_dihedral_deg,
    featurize_from_geometry,
    find_simple_rings,
    is_axis_degenerate,
    pairwise_distances,
    perceive_bonds,
    rodrigues_rotate_numpy,
    shared_atom_matrix,
    shortest_path_distances,
    validate_depth_order,
    wrap_deg,
)
from chemfix.constants import PLANE_CONJ, PLANE_RING, PLANE_SPSP


class TestChemAndDihedral(unittest.TestCase):
    def test_graph_perception_spd_and_line_graph(self) -> None:
        # Staggered butane C4 chain (bond lengths ~1.52 A)
        pos = np.array(
            [
                [0.0, 1.4, 0.0],
                [0.0, 0.0, 0.0],
                [1.52, 0.0, 0.0],
                [2.02, 1.35, 0.5],
            ],
            dtype=np.float32,
        )
        z = np.array([6, 6, 6, 6], dtype=np.int64)
        bonds = perceive_bonds(pos, z)
        self.assertEqual(bonds.shape, (3, 2))
        adj = adjacency_from_pairs(bonds, 4)
        spd = shortest_path_distances(adj)
        self.assertEqual(int(spd[0, 3]), 3)
        self.assertEqual(int(spd[1, 2]), 1)

        shared = shared_atom_matrix(bonds)
        self.assertEqual(int(shared[0, 1]), 1)
        self.assertEqual(int(shared[1, 2]), 2)
        self.assertEqual(int(shared[0, 2]), -1)

        feats = featurize_from_geometry(pos, z)
        self.assertEqual(feats.atom_fields.shape, (4, 7))
        self.assertEqual(feats.bond_fields.shape, (3, 5))

    def test_ring_finder(self) -> None:
        # 5-membered cyclopentane graph
        adj = [[1, 4], [0, 2], [1, 3], [2, 4], [3, 0]]
        rings = find_simple_rings(adj)
        self.assertEqual(len(rings), 1)
        self.assertEqual(len(rings[0]), 5)

    def test_rodrigues_rotation_sign_and_isometry(self) -> None:
        pos = np.array(
            [
                [0.0, 1.42, 0.0],
                [0.0, 0.0, 0.0],
                [1.54, 0.0, 0.0],
                [2.05, 1.15, 0.85],
                [2.85, 1.30, 1.45],
            ],
            dtype=np.float64,
        )
        quad = (0, 1, 2, 3)
        tau_before = compute_dihedral_deg(quad, pos)
        dist_before = pairwise_distances(pos)

        # Rotate subtree of atom 2 (atoms 3 and 4) by +47.5 deg
        delta_deg = 47.5
        sub_mask = np.array([False, False, False, True, True])
        axis = pos[2] - pos[1]
        pos_after = rodrigues_rotate_numpy(
            pos, pivot=pos[1], axis=axis, theta_rad=math.radians(delta_deg), subtree_mask=sub_mask
        )

        tau_after = compute_dihedral_deg(quad, pos_after)
        self.assertAlmostEqual(float(wrap_deg(tau_after - tau_before)), delta_deg, places=7)

        # Verify all covalent bond lengths (0-1, 1-2, 2-3, 3-4) are strictly preserved
        dist_after = pairwise_distances(pos_after)
        for u, v in ((0, 1), (1, 2), (2, 3), (3, 4)):
            self.assertAlmostEqual(float(dist_before[u, v]), float(dist_after[u, v]), places=5)

    def test_degenerate_axis_detection(self) -> None:
        # Collinear sp-sp alkyne chain (180 deg bond angle at f=1, r=2)
        collinear = np.array(
            [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.6, 0.0, 0.0], [3.5, 1.0, 0.0]],
            dtype=np.float64,
        )
        self.assertTrue(is_axis_degenerate((0, 1, 2, 3), collinear))

        non_collinear = np.array(
            [[0.0, 1.3, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.2, 0.4]],
            dtype=np.float64,
        )
        self.assertFalse(is_axis_degenerate((0, 1, 2, 3), non_collinear))

    def test_basin_label_1based_and_offset(self) -> None:
        # spsp centers: (180, +66, -66) -> slots 1, 2, 3
        cls_g_plus, delta_rad = assign_basin_label(71.0, PLANE_SPSP)
        self.assertEqual(cls_g_plus, 2)
        self.assertAlmostEqual(math.degrees(delta_rad), 5.0, places=6)

        cls_conj, delta_conj = assign_basin_label(-176.0, PLANE_CONJ)
        self.assertEqual(cls_conj, 2)  # 180 deg center
        self.assertAlmostEqual(math.degrees(delta_conj), 4.0, places=6)

        cls_ring, delta_ring = assign_basin_label(-40.0, PLANE_RING, ring_size=6)
        self.assertEqual(cls_ring, 2)  # -44 deg center
        self.assertAlmostEqual(math.degrees(delta_ring), 4.0, places=6)

    def test_so3_depth_order_validator(self) -> None:
        # 6-atom chain 0-1-2-3-4-5:
        # Op 0 rotates around (1, 2) moving subtree {3, 4, 5};
        # Op 1 rotates around (3, 4) subseteq {3, 4, 5} moving subtree {5}.
        quads = np.array([[0, 1, 2, 3], [2, 3, 4, 5]], dtype=np.int64)
        subs = np.array(
            [
                [False, False, False, True, True, True],
                [False, False, False, False, False, True],
            ],
            dtype=bool,
        )
        depths = np.array([1, 2], dtype=np.int64)
        self.assertEqual(validate_depth_order(quads, subs, depths), 0)

        # Reversed execution order violates SO(3) non-commutativity invariant
        self.assertGreater(
            validate_depth_order(quads[::-1], subs[::-1], depths[::-1]),
            0,
        )


if __name__ == "__main__":
    unittest.main()
