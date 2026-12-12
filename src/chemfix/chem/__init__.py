"""Pure-NumPy chemistry, molecular graph, and dihedral utilities."""

from __future__ import annotations

from .dihedral import (
    assign_basin_label,
    basin_centers_deg,
    basin_centers_rad,
    compute_dihedral_deg,
    is_axis_degenerate,
    reconstruct_oracle_dft_pos_numpy,
    rodrigues_rotate_numpy,
    sample_basin_conformer_numpy,
    validate_depth_order,
    wrap_deg,
    wrap_rad,
)
from .features import (
    MolFeatures,
    atom_class_of,
    compute_scaffold_key,
    featurize_from_geometry,
    featurize_from_record,
    rdkit_available,
    rebuild_rdkit_mol,
)
from .planes import build_inference_plan
from .graph import (
    adjacency_from_pairs,
    component_without_edge,
    covalent_radius,
    find_simple_rings,
    pairwise_distances,
    perceive_bonds,
    shared_atom_matrix,
    shortest_path_distances,
)

__all__ = [
    "MolFeatures",
    "adjacency_from_pairs",
    "assign_basin_label",
    "atom_class_of",
    "basin_centers_deg",
    "basin_centers_rad",
    "build_inference_plan",
    "component_without_edge",
    "compute_dihedral_deg",
    "compute_scaffold_key",
    "covalent_radius",
    "featurize_from_geometry",
    "featurize_from_record",
    "find_simple_rings",
    "is_axis_degenerate",
    "pairwise_distances",
    "perceive_bonds",
    "rdkit_available",
    "rebuild_rdkit_mol",
    "reconstruct_oracle_dft_pos_numpy",
    "rodrigues_rotate_numpy",
    "sample_basin_conformer_numpy",
    "shared_atom_matrix",
    "shortest_path_distances",
    "validate_depth_order",
    "wrap_deg",
    "wrap_rad",
]
