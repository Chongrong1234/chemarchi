"""Single source of truth for physical constants, vocabularies, and array schemas.

This module intentionally has **zero PyTorch or RDKit dependencies** so that
offline data builders, validators, calibration utilities, and lightweight CLI
commands never pull heavy runtime libraries.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Physical & geometric thresholds
# ---------------------------------------------------------------------------
HA_TO_MEV: float = 27211.386245988
HA_TO_KCAL: float = 627.5094740631
EV_TO_MEV: float = 1000.0
KCAL_TO_MEV: float = HA_TO_MEV / HA_TO_KCAL  # 43.3641153087705 meV per (kcal/mol)

BOND_THRESHOLD_ALPHA: float = 1.15
ATOM_MASK_CUTOFF_ANGSTROM: float = 5.0
DEGENERATE_AXIS_ANGLE_DEG: float = 175.0
TAU_SELF_CHECK_TOL_DEG: float = 0.05

# Cordero et al. (2008) covalent radii in Angstrom, keyed by atomic number Z.
COVALENT_RADII: dict[int, float] = {
    1: 0.31, 2: 0.28, 3: 1.28, 4: 0.96, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66,
    9: 0.57, 10: 0.58, 11: 1.66, 12: 1.41, 13: 1.21, 14: 1.11, 15: 1.07,
    16: 1.05, 17: 1.02, 18: 1.06, 19: 2.03, 20: 1.76, 21: 1.70, 22: 1.60,
    23: 1.53, 24: 1.39, 25: 1.50, 26: 1.42, 27: 1.38, 28: 1.24, 29: 1.32,
    30: 1.22, 31: 1.22, 32: 1.20, 33: 1.19, 34: 1.20, 35: 1.20, 36: 1.16,
    44: 1.46, 45: 1.42, 46: 1.39, 47: 1.45, 78: 1.36, 79: 1.36,
}
DEFAULT_COVALENT_RADIUS: float = 1.50

ELEMENT_SYMBOL: dict[int, str] = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P",
    16: "S", 17: "Cl", 34: "Se", 35: "Br", 53: "I",
}
SYMBOL_TO_Z: dict[str, int] = {sym: z for z, sym in ELEMENT_SYMBOL.items()}

# ---------------------------------------------------------------------------
# Atom & bond categorical vocabularies (0 is reserved for padding in fields)
# ---------------------------------------------------------------------------
ATOM_VOCAB: tuple[str, ...] = (
    "H", "C", "N", "O", "F", "OTHER",
    "B", "Si", "P", "S", "Cl", "Br", "I", "Se",
)
OTHER_CLASS: int = ATOM_VOCAB.index("OTHER")  # 5
N_ATOM_CLASSES: int = len(ATOM_VOCAB)         # 14

Z_TO_CLASS: dict[int, int] = {
    1: 0, 6: 1, 7: 2, 8: 3, 9: 4,
    5: 6, 14: 7, 15: 8, 16: 9, 17: 10, 35: 11, 53: 12, 34: 13,
}
# Reverse mapping for models taking atomic number Z (OTHER falls back to Carbon=6)
CLASS_TO_Z: tuple[int, ...] = (1, 6, 7, 8, 9, 6, 5, 14, 15, 16, 17, 35, 53, 34)

ATOM_FIELDS: tuple[tuple[str, int], ...] = (
    ("type", N_ATOM_CLASSES + 1),  # 15
    ("degree", 8),                 # 0..6 + pad
    ("charge", 4),                 # -1, 0, +1 + pad
    ("num_h", 6),                  # 0..4 + pad
    ("hybrid", 6),                 # unk, s, sp, sp2, sp3 + pad
    ("aromatic", 3),               # no, yes + pad
    ("ring", 3),                   # no, yes + pad
)
ATOM_FIELD_NAMES: tuple[str, ...] = tuple(name for name, _ in ATOM_FIELDS)
ATOM_FIELD_SIZES: tuple[int, ...] = tuple(size for _, size in ATOM_FIELDS)

BOND_TYPES: tuple[str, ...] = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
N_BOND_CLASSES: int = len(BOND_TYPES) + 1  # 5 (+ pad/unknown)

BOND_FIELDS: tuple[tuple[str, int], ...] = (
    ("type", N_BOND_CLASSES),      # 5
    ("conjugated", 3),             # no, yes + pad
    ("ring", 3),                   # no, yes + pad
    ("atom_i", N_ATOM_CLASSES + 1),
    ("atom_j", N_ATOM_CLASSES + 1),
)
BOND_FIELD_NAMES: tuple[str, ...] = tuple(name for name, _ in BOND_FIELDS)
BOND_FIELD_SIZES: tuple[int, ...] = tuple(size for _, size in BOND_FIELDS)

HYBRID_UNKNOWN: int = 1
HYBRID_S: int = 2
HYBRID_SP: int = 3
HYBRID_SP2: int = 4
HYBRID_SP3: int = 5

# ---------------------------------------------------------------------------
# Explicit soft plane taxonomy & 21M-plane calibrated DFT basin centers
# ---------------------------------------------------------------------------
PLANE_PAD: int = 0
PLANE_CONJ: int = 1     # (1) Conjugated inter-plane torsion (sp2-sp2 across components)
PLANE_SPSP: int = 2     # (2) sp3-sp3 triangular inter-plane torsion
PLANE_SP2SP3: int = 3   # (3) sp2-sp3 mixed inter-plane torsion
PLANE_RING: int = 4     # (4) Saturated ring puckering around virtual diagonal axis
N_PLANE_TYPES: int = 4

PLANE_TYPE_IDS: tuple[int, ...] = (PLANE_CONJ, PLANE_SPSP, PLANE_SP2SP3, PLANE_RING)
PLANE_TYPE_NAMES: dict[int, str] = {
    PLANE_CONJ: "conj",
    PLANE_SPSP: "spsp",
    PLANE_SP2SP3: "sp2sp3",
    PLANE_RING: "ring",
}

# Calibrated from 21M DFT planes across QM9 + PCQM4Mv2 + Molecule3D:
# - conj: cis/trans planar basins {0 deg, 180 deg} (90 deg is an energy barrier)
# - spsp: staggered {180 deg, +66 deg, -66 deg}
# - sp2sp3: {180 deg, +73 deg, -73 deg}
BASIN_CENTERS_DEG: dict[int, tuple[float, ...]] = {
    PLANE_CONJ: (0.0, 180.0),
    PLANE_SPSP: (180.0, 66.0, -66.0),
    PLANE_SP2SP3: (180.0, 73.0, -73.0),
}
BASIN_CENTERS_RAD: dict[int, tuple[float, ...]] = {
    ptype: tuple(math.radians(deg) for deg in centers)
    for ptype, centers in BASIN_CENTERS_DEG.items()
}

# Saturated ring puckering half-angle magnitudes (deg), keyed by ring size (4..7)
RING_PUCKER_CENTERS_DEG: dict[int, float] = {
    4: 20.0,
    5: 25.0,
    6: 44.0,
    7: 47.0,
}
RING_PUCKER_CENTERS_RAD: dict[int, float] = {
    size: math.radians(deg) for size, deg in RING_PUCKER_CENTERS_DEG.items()
}
RING_PUCKER_N_CLASSES: int = 2
MAX_BASIN_CLASSES: int = 3

# Internal coordinate RBF range (Angstroms) covering C-H (1.09) to C-C/hetero bonds
IC_RBF_MIN: float = 0.8
IC_RBF_MAX: float = 2.2

# ---------------------------------------------------------------------------
# Quantum property targets & binary cache/plan array schemas
# ---------------------------------------------------------------------------
TARGET_NAMES: tuple[str, ...] = (
    "mu", "alpha", "homo", "lumo", "gap", "r2",
    "zpve", "u0", "u298", "h298", "g298", "cv",
)
N_TARGETS: int = len(TARGET_NAMES)  # 12
GAP_TARGET_INDEX: int = TARGET_NAMES.index("gap")  # 4

# Canonical benchmark physical units & JSONL key aliases across QM9 / Molecule3D / OGB-PCQM4Mv2
QM9_ENERGETIC_TARGETS: frozenset[str] = frozenset(
    {"homo", "lumo", "gap", "zpve", "u0", "u298", "h298", "g298"}
)
TARGET_UNITS: dict[str, str] = {
    "mu": "D",
    "alpha": "Bohr^3",
    "homo": "meV",
    "lumo": "meV",
    "gap": "meV",
    "r2": "Bohr^2",
    "zpve": "meV",
    "u0": "meV",
    "u298": "meV",
    "h298": "meV",
    "g298": "meV",
    "cv": "cal/(mol*K)",
}
TARGET_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "mu": ("mu", "dipole"),
    "alpha": ("alpha", "polarizability"),
    "homo": ("homo", "HOMO"),
    "lumo": ("lumo", "LUMO"),
    "gap": ("gap", "homolumogap", "homo_lumo_gap"),
    "r2": ("r2", "R2"),
    "zpve": ("zpve", "ZPVE"),
    "u0": ("u0", "U0"),
    "u298": ("u298", "U", "U298"),
    "h298": ("h298", "H", "H298"),
    "g298": ("g298", "G", "G298"),
    "cv": ("cv", "Cv", "CV"),
}

# Complete canonical single-task benchmark property sets per dataset
PCQ_TASKS: tuple[str, ...] = ("gap",)
M3D_TASKS: tuple[str, ...] = ("mu", "homo", "lumo", "gap")
QM9_TASKS: tuple[str, ...] = TARGET_NAMES
DATASET_TASKS: dict[str, tuple[str, ...]] = {
    "pcq": PCQ_TASKS,
    "m3d": M3D_TASKS,
    "m3d_scaffold": M3D_TASKS,
    "qm9": QM9_TASKS,
}

# Standard IUPAC atomic weights for Z = 0..54 (used for center-of-mass in <R^2> readout without ASE)
ATOMIC_MASSES_BY_Z: tuple[float, ...] = (
    0.0,
    1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180,
    22.990, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078,
    44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38,
    69.723, 72.630, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224,
    92.906, 95.95, 98.0, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71,
    121.76, 127.60, 126.90, 131.29,
)

DEFAULT_VAL_SIZE: int = 10_000
DEFAULT_TEST_SIZE: int = 10_831

# Official GotenNet / DeMol / OGB-LSC / Molecule3D benchmark split protocols
QM9_TRAIN_SIZE: int = 110_000
QM9_VAL_SIZE: int = 10_000
QM9_GOTEN_SEED: int = 1

PCQ_OFFICIAL_TRAIN_SIZE: int = 3_378_606
PCQ_OFFICIAL_VALID_SIZE: int = 73_545
PCQ_OFFICIAL_TESTDEV_SIZE: int = 37_742
PCQ_INTERNAL_VAL_SIZE: int = 73_257

# Official Molecule3D (Xu et al., NeurIPS 2021; GotenNet, ICLR 2025): 60% / 20% / 20% (6:2:2)
M3D_OFFICIAL_TRAIN_FRAC: float = 0.60
M3D_OFFICIAL_VAL_FRAC: float = 0.20
M3D_OFFICIAL_TEST_FRAC: float = 0.20
M3D_RANDOM_VAL_SIZE: int = 779_929
M3D_RANDOM_TEST_SIZE: int = 779_930
M3D_SCAFFOLD_VAL_FRAC: float = M3D_OFFICIAL_VAL_FRAC
M3D_SCAFFOLD_TEST_FRAC: float = M3D_OFFICIAL_TEST_FRAC

# Pre-registered Gate 4 (Prior Gate) threshold (§8 & §10: > 0.585 small-scale lower bound)
PRIOR_GATE_BASIN_ACC_THRESHOLD: float = 0.585

CACHE_ARRAYS: tuple[str, ...] = (
    "z",
    "atom_class",
    "atom_fields",
    "pos",
    "atom_offsets",
    "bond_pairs",
    "bond_fields",
    "bond_class",
    "bond_offsets",
    "spd",
    "spd_offsets",
    "spd_line",
    "spd_line_offsets",
    "line_shared",
    "line_shared_offsets",
    "targets",
    "index",
)

PLAN_ARRAYS: tuple[str, ...] = (
    "n_atoms",
    "quad_atoms",
    "quad_offsets",
    "quad_suboffsets",
    "quad_sub",
    "quad_type",
    "quad_basin",
    "quad_delta",
    "quad_ring",
    "quad_depth",
)
