"""Pure-NumPy rMD17 trajectory loader, 950/50 split protocol, and synthetic MD generator.

Zero PyTorch dependency so offline validation and tests preserve the core import boundary.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..chem.features import MolFeatures, featurize_from_geometry
from ..chem.graph import adjacency_from_pairs

RMD17_MOLECULES: tuple[str, ...] = (
    "aspirin",
    "azobenzene",
    "benzene",
    "ethanol",
    "malonaldehyde",
    "naphthalene",
    "paracetamol",
    "salicylic",
    "toluene",
    "uracil",
)


@dataclass
class RMD17Bundle:
    """Loaded rMD17 single-molecule MD trajectory, static graph topology, and split indices."""

    molecule: str
    z: np.ndarray               # (N_atoms,) int64
    coords: np.ndarray          # (N_frames, N_atoms, 3) float32 (Angstrom)
    energies: np.ndarray        # (N_frames,) float64 (kcal/mol)
    forces: np.ndarray          # (N_frames, N_atoms, 3) float32 (kcal / (mol * Angstrom))
    mol_feats: MolFeatures      # Static covalent graph topology from reference frame
    quad_atoms: np.ndarray      # (Q, 4) int64 heavy/all-atom torsion quads for IC features
    train_idx: np.ndarray       # (N_train,) int64
    val_idx: np.ndarray         # (N_val,) int64
    test_idx: np.ndarray        # (N_test,) int64
    split_id: int


def _enumerate_torsion_quads(z: np.ndarray, bond_pairs: np.ndarray) -> np.ndarray:
    """Enumerate canonical 4-atom dihedral paths ``a-u-v-d`` along non-terminal bonds."""
    n = int(len(z))
    adj = adjacency_from_pairs(bond_pairs, n)
    neighbors = [np.flatnonzero(adj[i]).tolist() for i in range(n)]
    quads: list[tuple[int, int, int, int]] = []
    for pair in bond_pairs:
        u, v = int(pair[0]), int(pair[1])
        # Prefer heavy-atom anchors when available; fall back to any bonded neighbor
        nu_heavy = [a for a in neighbors[u] if a != v and int(z[a]) > 1]
        nv_heavy = [d for d in neighbors[v] if d != u and int(z[d]) > 1]
        nu = nu_heavy or [a for a in neighbors[u] if a != v]
        nv = nv_heavy or [d for d in neighbors[v] if d != u]
        if nu and nv and min(nu) != min(nv):
            quads.append((min(nu), u, v, min(nv)))
    if not quads:
        return np.zeros((0, 4), dtype=np.int64)
    return np.asarray(quads, dtype=np.int64)


def _read_index_csv(path: str) -> np.ndarray:
    indices: list[int] = []
    with open(path, encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            for tok in row:
                tok = tok.strip()
                if tok:
                    indices.append(int(tok))
    return np.asarray(indices, dtype=np.int64)


def load_rmd17_npz(
    npz_path: str,
    *,
    molecule: str | None = None,
    split_id: int = 1,
    n_train: int = 950,
    n_val: int = 50,
    n_test: int | None = None,
    seed: int = 42,
    index_dir: str | None = None,
) -> RMD17Bundle:
    """Load an rMD17 ``.npz`` archive under the standard 950 train / 50 val protocol."""
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"rMD17 NPZ file not found: {npz_path}")
    if not (1 <= int(split_id) <= 5):
        raise ValueError(f"split_id must be in 1..5, got {split_id}")

    raw = np.load(npz_path, allow_pickle=False)
    z_key = "nuclear_charges" if "nuclear_charges" in raw.files else "z"
    e_key = "energies" if "energies" in raw.files else "E"
    f_key = "forces" if "forces" in raw.files else "F"
    c_key = "coords" if "coords" in raw.files else "R"

    z = np.asarray(raw[z_key], dtype=np.int64).reshape(-1)
    coords = np.asarray(raw[c_key], dtype=np.float32)
    energies = np.asarray(raw[e_key], dtype=np.float64).reshape(-1)
    forces = np.asarray(raw[f_key], dtype=np.float32)

    n_frames = int(coords.shape[0])
    if n_frames < 6:
        raise ValueError(f"rMD17 archive {npz_path!r} has too few frames ({n_frames} < 6)")

    mol_name = molecule or os.path.splitext(os.path.basename(npz_path))[0].replace("rmd17_", "")
    feats = featurize_from_geometry(coords[0], z)
    quads = _enumerate_torsion_quads(z, feats.bond_pairs)

    # Check for official rMD17 split CSVs (index_train_01.csv / index_test_01.csv)
    cand_dirs = [d for d in (index_dir, os.path.dirname(os.path.abspath(npz_path)), os.path.join(os.path.dirname(os.path.abspath(npz_path)), "..", "splits")) if d]
    train_csv = None
    test_csv = None
    for d in cand_dirs:
        tc = os.path.join(d, f"index_train_{int(split_id):02d}.csv")
        ec = os.path.join(d, f"index_test_{int(split_id):02d}.csv")
        if os.path.isfile(tc) and os.path.isfile(ec):
            train_csv, test_csv = tc, ec
            break

    rng = np.random.default_rng(int(seed) + int(split_id) * 997)
    if train_csv and test_csv:
        pool_1000 = _read_index_csv(train_csv)
        pool_1000 = pool_1000[pool_1000 < n_frames]
        perm = rng.permutation(len(pool_1000))
        eff_val = min(int(n_val), max(1, len(pool_1000) // 10))
        eff_tr = min(int(n_train), len(pool_1000) - eff_val)
        val_idx = pool_1000[perm[:eff_val]]
        train_idx = pool_1000[perm[eff_val : eff_val + eff_tr]]
        test_idx = _read_index_csv(test_csv)
        test_idx = test_idx[test_idx < n_frames]
        if n_test is not None and len(test_idx) > n_test:
            test_idx = test_idx[: int(n_test)]
    else:
        perm = rng.permutation(n_frames)
        if n_frames >= (n_train + n_val + 10):
            eff_tr, eff_val = int(n_train), int(n_val)
        else:
            eff_tr = max(2, int(round(n_frames * 0.7)))
            eff_val = max(1, int(round(n_frames * 0.15)))
        train_idx = perm[:eff_tr]
        val_idx = perm[eff_tr : eff_tr + eff_val]
        rem = perm[eff_tr + eff_val :]
        test_idx = rem[: int(n_test)] if (n_test is not None and len(rem) > n_test) else rem

    return RMD17Bundle(
        molecule=mol_name,
        z=z,
        coords=coords,
        energies=energies,
        forces=forces,
        mol_feats=feats,
        quad_atoms=quads,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        split_id=int(split_id),
    )


def _analytic_potential_energy(pos: np.ndarray) -> float:
    """Smooth harmonic bond + angle + 1-4 dihedral proxy potential (kcal/mol)."""
    bonds = ((0, 1, 1.52, 80.0), (1, 2, 1.52, 80.0), (2, 3, 1.52, 80.0))
    e = -150_000.0
    for i, j, r0, k_b in bonds:
        rij = float(np.linalg.norm(pos[j] - pos[i]))
        e += 0.5 * k_b * ((rij - r0) ** 2)
    for i, j, k, c0, k_a in ((0, 1, 2, -0.333, 25.0), (1, 2, 3, -0.333, 25.0)):
        u = pos[i] - pos[j]
        v = pos[k] - pos[j]
        cos_th = float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
        e += 0.5 * k_a * ((cos_th - c0) ** 2)
    r14 = float(np.linalg.norm(pos[3] - pos[0]))
    e += 2.5 * ((r14 - 3.85) ** 2)
    return float(e)


def write_synthetic_rmd17_npz(
    npz_path: str,
    *,
    n_frames: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Write a synthetic conservative-force rMD17 ``.npz`` archive for smoke & CI tests."""
    rng = np.random.default_rng(seed)
    base_pos = np.array(
        [
            [0.00, 1.42, 0.00],
            [0.00, 0.00, 0.00],
            [1.52, 0.00, 0.00],
            [2.04, 1.30, 0.52],
        ],
        dtype=np.float64,
    )
    z = np.array([6, 6, 6, 6], dtype=np.int32)
    coords = np.zeros((n_frames, 4, 3), dtype=np.float32)
    energies = np.zeros(n_frames, dtype=np.float64)
    forces = np.zeros((n_frames, 4, 3), dtype=np.float32)

    eps = 1e-5
    for f_idx in range(n_frames):
        pts = base_pos + rng.normal(0.0, 0.08, size=base_pos.shape)
        e0 = _analytic_potential_energy(pts)
        grad = np.zeros_like(pts)
        for a in range(4):
            for c in range(3):
                pts[a, c] += eps
                ep = _analytic_potential_energy(pts)
                pts[a, c] -= 2.0 * eps
                em = _analytic_potential_energy(pts)
                pts[a, c] += eps
                grad[a, c] = (ep - em) / (2.0 * eps)
        coords[f_idx] = pts.astype(np.float32)
        energies[f_idx] = e0
        forces[f_idx] = (-grad).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(npz_path)) or ".", exist_ok=True)
    np.savez(
        npz_path,
        nuclear_charges=z,
        coords=coords,
        energies=energies,
        forces=forces,
    )
    return {"npz_path": npz_path, "n_frames": n_frames, "n_atoms": 4}
