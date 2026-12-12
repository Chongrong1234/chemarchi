"""Molecular atom/bond categorical featurization (RDKit primary + NumPy fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..constants import (
    HYBRID_S,
    HYBRID_SP,
    HYBRID_SP2,
    HYBRID_SP3,
    HYBRID_UNKNOWN,
    OTHER_CLASS,
    Z_TO_CLASS,
)
from .graph import (
    adjacency_from_pairs,
    find_simple_rings,
    perceive_bonds,
    shared_atom_matrix,
    shortest_path_distances,
)


@dataclass
class MolFeatures:
    """Ragged per-molecule graph and categorical features (no padding)."""

    z: np.ndarray            # (N,) int64 atomic numbers
    atom_class: np.ndarray   # (N,) int64 in [0, N_ATOM_CLASSES)
    atom_fields: np.ndarray  # (N, 7) int16 categorical indices (0=pad)
    pos: np.ndarray          # (N, 3) float32 3D coordinates
    bond_pairs: np.ndarray   # (M, 2) int32 canonical pairs (i < j)
    bond_fields: np.ndarray  # (M, 5) int16 categorical indices (0=pad)
    bond_class: np.ndarray   # (M,) int64 in [0, N_BOND_CLASSES)
    spd: np.ndarray          # (N, N) int8 shortest-path distance
    line_shared: np.ndarray  # (M, M) int16 shared endpoint index (-1 if none)
    spd_line: np.ndarray     # (M, M) int8 line-graph shortest-path distance


def rdkit_available() -> bool:
    """Return True if RDKit can be imported."""
    try:
        from rdkit import Chem  # noqa: F401

        return True
    except ImportError:
        return False


def atom_class_of(atomic_numbers: np.ndarray) -> np.ndarray:
    """Map atomic numbers ``Z`` to vocabulary class indices ``0..N_ATOM_CLASSES-1``."""
    z = np.asarray(atomic_numbers, dtype=np.int64)
    return np.array([Z_TO_CLASS.get(int(zi), OTHER_CLASS) for zi in z], dtype=np.int64)


def rebuild_rdkit_mol(z: list[int] | np.ndarray, bonds: list[list[int]] | np.ndarray) -> Any | None:
    """Deterministically reconstruct an RDKit ``Mol`` from recorded ``(z, bonds)``."""
    from rdkit import Chem

    rw = Chem.RWMol()
    for zz in z:
        rw.AddAtom(Chem.Atom(int(zz)))
    bond_types = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }
    for bond in bonds:
        a, b, order = int(bond[0]), int(bond[1]), int(bond[2])
        rw.AddBond(a, b, bond_types.get(order, Chem.BondType.SINGLE))
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def compute_scaffold_key(
    z: list[int] | np.ndarray,
    bonds: list[list[int]] | np.ndarray,
    *,
    mol: Any | None = None,
) -> str:
    """Compute canonical Bemis-Murcko scaffold key (RDKit primary + topological 2-core fallback).

    When RDKit is available, returns ``MurckoScaffoldSmiles(includeChirality=False)``.
    When RDKit is absent, extracts the graph-theoretic Bemis-Murcko framework by
    iteratively pruning hydrogens and terminal degree-1 heavy substituents down to
    the 2-core (all ring systems + inter-ring linkers), then computes a 3-round
    Weisfeiler-Lehman canonical signature invariant to atom permutation.
    """
    if mol is not None:
        try:
            from rdkit.Chem.Scaffolds import MurckoScaffold

            return str(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False))
        except Exception:
            pass

    z_arr = [int(x) for x in z]
    n = len(z_arr)
    active = {i for i, zi in enumerate(z_arr) if zi > 1}
    adj: dict[int, list[tuple[int, int]]] = {i: [] for i in active}
    for b in bonds:
        u, v = int(b[0]), int(b[1])
        order = int(b[2]) if len(b) > 2 else 1
        if u in active and v in active:
            adj[u].append((v, order))
            adj[v].append((u, order))

    # Iteratively prune degree-<=1 heavy substituents to obtain the Bemis-Murcko 2-core
    changed = True
    while changed and active:
        changed = False
        leaves = [u for u in active if sum(1 for v, _ in adj[u] if v in active) <= 1]
        if leaves:
            for u in leaves:
                active.discard(u)
            changed = True

    if not active:
        return ""  # Acyclic molecules share the empty Murcko scaffold (identical to RDKit "")

    labels = {
        u: f"{z_arr[u]}:{sum(1 for v, _ in adj[u] if v in active)}"
        for u in active
    }
    for _ in range(3):
        next_labels: dict[int, str] = {}
        for u in active:
            nb_sigs = sorted(
                f"{order}-{labels[v]}" for v, order in adj[u] if v in active
            )
            next_labels[u] = f"{labels[u]}({','.join(nb_sigs)})"
        labels = next_labels
    return "topo:" + "|".join(sorted(labels.values()))


def featurize_from_record(
    z: list[int] | np.ndarray,
    pos: list[list[float]] | np.ndarray,
    bonds: list[list[int]] | np.ndarray,
    *,
    mol: Any | None = None,
    allow_no_rdkit: bool = False,
) -> MolFeatures | None:
    """Build ``MolFeatures`` from a ``pairs`` record ``(z, pos, bonds)``.

    Uses RDKit by default for exact hybridization/conjugation/ring perception,
    with an optional pure-NumPy topological fallback when ``allow_no_rdkit=True``.
    """
    z_arr = np.asarray(z, dtype=np.int64)
    pos_arr = np.asarray(pos, dtype=np.float32)
    n = z_arr.shape[0]
    atom_class = atom_class_of(z_arr)

    if mol is None and rdkit_available():
        mol = rebuild_rdkit_mol(z_arr, bonds)
        if mol is None:
            return None

    if mol is None and not allow_no_rdkit:
        raise ImportError(
            "RDKit is required for production pairs featurization (SSSR ring determinism). "
            "Install rdkit or pass allow_no_rdkit=True for testing."
        )

    # Canonicalize bond pair ordering: i < j, sorted lexicographically by i*n + j
    raw_pairs = np.asarray([[int(b[0]), int(b[1])] for b in bonds], dtype=np.int32)
    if raw_pairs.size > 0:
        pairs = np.sort(raw_pairs, axis=1)
        order_idx = np.argsort(pairs[:, 0].astype(np.int64) * n + pairs[:, 1].astype(np.int64))
        pairs = pairs[order_idx]
    else:
        pairs = np.zeros((0, 2), dtype=np.int32)
    m = pairs.shape[0]

    rec_bonds: dict[tuple[int, int], tuple[int, int]] = {}
    for b in bonds:
        key = (min(int(b[0]), int(b[1])), max(int(b[0]), int(b[1])))
        in_ring = int(b[3]) if len(b) > 3 else 0
        rec_bonds[key] = (int(b[2]), in_ring)

    atom_fields = np.zeros((n, 7), dtype=np.int16)
    bond_fields = np.zeros((m, 5), dtype=np.int16)
    bond_class = np.zeros(m, dtype=np.int64)

    if mol is not None:
        for idx, atom in enumerate(mol.GetAtoms()):
            atom_fields[idx, 0] = atom_class[idx] + 1
            atom_fields[idx, 1] = min(atom.GetDegree(), 6) + 1
            chg = atom.GetFormalCharge()
            atom_fields[idx, 2] = 2 if chg == 0 else (1 if chg < 0 else 3)
            atom_fields[idx, 3] = min(atom.GetTotalNumHs(), 4) + 1
            hyb = str(atom.GetHybridization())
            atom_fields[idx, 4] = {
                "S": HYBRID_S,
                "SP": HYBRID_SP,
                "SP2": HYBRID_SP2,
                "SP3": HYBRID_SP3,
            }.get(hyb, HYBRID_UNKNOWN)
            atom_fields[idx, 5] = 2 if atom.GetIsAromatic() else 1
            atom_fields[idx, 6] = 2 if atom.IsInRing() else 1

        rdkit_bonds = {
            (min(int(rb.GetBeginAtomIdx()), int(rb.GetEndAtomIdx())),
             max(int(rb.GetBeginAtomIdx()), int(rb.GetEndAtomIdx()))): rb
            for rb in mol.GetBonds()
        }
        for k in range(m):
            a, b = int(pairs[k, 0]), int(pairs[k, 1])
            order, in_ring = rec_bonds[(a, b)]
            cls = order if 1 <= order <= 4 else 0
            bond_class[k] = cls
            bond_fields[k, 0] = cls
            rb = rdkit_bonds.get((a, b))
            bond_fields[k, 1] = 2 if (rb is not None and rb.GetIsConjugated()) else 1
            bond_fields[k, 2] = 2 if in_ring else 1
            bond_fields[k, 3] = atom_class[a] + 1
            bond_fields[k, 4] = atom_class[b] + 1
    else:
        _fill_numpy_fields(
            z_arr, atom_class, pairs, rec_bonds, atom_fields, bond_fields, bond_class
        )

    adj = adjacency_from_pairs(pairs, n)
    spd = shortest_path_distances(adj)
    shared = shared_atom_matrix(pairs)
    spd_line = (
        shortest_path_distances(shared >= 0)
        if m > 0
        else np.zeros((0, 0), dtype=np.int8)
    )
    return MolFeatures(
        z=z_arr,
        atom_class=atom_class,
        atom_fields=atom_fields,
        pos=pos_arr,
        bond_pairs=pairs,
        bond_fields=bond_fields,
        bond_class=bond_class,
        spd=spd,
        line_shared=shared,
        spd_line=spd_line,
    )


def featurize_from_geometry(pos: np.ndarray, z: np.ndarray) -> MolFeatures:
    """Pure-NumPy fallback featurizer from raw ``(pos, z)`` coordinates."""
    z_arr = np.asarray(z, dtype=np.int64)
    pos_arr = np.asarray(pos, dtype=np.float32)
    pairs = perceive_bonds(pos_arr, z_arr)
    adj_list: list[list[int]] = [[] for _ in range(len(z_arr))]
    for a, b in pairs:
        adj_list[int(a)].append(int(b))
        adj_list[int(b)].append(int(a))
    rings = find_simple_rings(adj_list)
    ring_edges: set[tuple[int, int]] = set()
    for r in rings:
        for idx in range(len(r)):
            u, v = r[idx], r[(idx + 1) % len(r)]
            ring_edges.add((min(u, v), max(u, v)))
    bonds = [
        [int(a), int(b), 1, 1 if (int(a), int(b)) in ring_edges else 0]
        for a, b in pairs
    ]
    feats = featurize_from_record(z_arr, pos_arr, bonds, allow_no_rdkit=True)
    assert feats is not None
    return feats


def _fill_numpy_fields(
    z_arr: np.ndarray,
    atom_class: np.ndarray,
    pairs: np.ndarray,
    rec_bonds: dict[tuple[int, int], tuple[int, int]],
    atom_fields: np.ndarray,
    bond_fields: np.ndarray,
    bond_class: np.ndarray,
) -> None:
    """Topological field approximation when RDKit is unavailable."""
    n = z_arr.shape[0]
    m = pairs.shape[0]
    deg = np.zeros(n, dtype=np.int64)
    num_h = np.zeros(n, dtype=np.int64)
    in_ring_atom = np.zeros(n, dtype=bool)
    is_arom_atom = np.zeros(n, dtype=bool)
    max_order = np.ones(n, dtype=np.int64)
    unsat_atom = np.zeros(n, dtype=bool)

    for k in range(m):
        a, b = int(pairs[k, 0]), int(pairs[k, 1])
        order, in_ring = rec_bonds[(a, b)]
        deg[a] += 1
        deg[b] += 1
        if z_arr[b] == 1:
            num_h[a] += 1
        if z_arr[a] == 1:
            num_h[b] += 1
        if in_ring:
            in_ring_atom[a] = True
            in_ring_atom[b] = True
        if order == 4:
            is_arom_atom[a] = True
            is_arom_atom[b] = True
        if order in (2, 3, 4):
            unsat_atom[a] = True
            unsat_atom[b] = True
        max_order[a] = max(max_order[a], order)
        max_order[b] = max(max_order[b], order)

    for i in range(n):
        atom_fields[i, 0] = atom_class[i] + 1
        atom_fields[i, 1] = min(int(deg[i]), 6) + 1
        atom_fields[i, 2] = 2  # neutral
        atom_fields[i, 3] = min(int(num_h[i]), 4) + 1
        if z_arr[i] == 1:
            hyb = HYBRID_S
        elif max_order[i] == 3:
            hyb = HYBRID_SP
        elif is_arom_atom[i] or max_order[i] == 2:
            hyb = HYBRID_SP2
        else:
            hyb = HYBRID_SP3
        atom_fields[i, 4] = hyb
        atom_fields[i, 5] = 2 if is_arom_atom[i] else 1
        atom_fields[i, 6] = 2 if in_ring_atom[i] else 1

    for k in range(m):
        a, b = int(pairs[k, 0]), int(pairs[k, 1])
        order, in_ring = rec_bonds[(a, b)]
        cls = order if 1 <= order <= 4 else 0
        bond_class[k] = cls
        bond_fields[k, 0] = cls
        is_conj = order in (2, 3, 4) or (unsat_atom[a] and unsat_atom[b])
        bond_fields[k, 1] = 2 if is_conj else 1
        bond_fields[k, 2] = 2 if in_ring else 1
        bond_fields[k, 3] = atom_class[a] + 1
        bond_fields[k, 4] = atom_class[b] + 1
