"""Official SMILES-only split converter (OGB-LSC PCQM4Mv2 ``valid`` / ``test-dev`` & M3D).

Generates single-conformer RDKit 3D geometries aligned with DeMol (ICLR 2026) /
Uni-Mol (ICLR 2023) ``inner_smi2coords`` (single deterministic ETKDG embedding +
optional single-conformer local relaxation, ZERO multi-conformer MMFF energy screening)
+ online SO(3) inference surgery plans with a zero-drop fallback guarantee.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import time
from multiprocessing import Pool
from typing import Any

import numpy as np

from ..chem.features import MolFeatures, atom_class_of, featurize_from_record, rdkit_available
from ..chem.planes import build_inference_plan
from ..constants import EV_TO_MEV, GAP_TARGET_INDEX, HA_TO_MEV, N_TARGETS
from .cache_io import write_cache, write_plans


def _single_atom_fallback_features(z_list: list[int], pos_arr: np.ndarray) -> MolFeatures:
    """Construct valid 1-self-bond ``MolFeatures`` for 0-bond single-atom/ionic SMILES.

    OGB-LSC PCQM4Mv2 ``valid`` (73,545 rows) and ``test-dev`` (37,742 rows) evaluate
    1-to-1 row alignment with zero dropped molecules. Adding a self-edge ``(0, 0)``
    with padding bond class ``0`` allows dual-graph models to process noble-gas or
    monatomic ions cleanly without dropping any official benchmark row.
    """
    z_arr = np.asarray(z_list, dtype=np.int64)
    n = int(len(z_arr))
    ac = atom_class_of(z_arr)
    atom_fields = np.zeros((n, 7), dtype=np.int16)
    for i in range(n):
        atom_fields[i, 0] = ac[i] + 1
        atom_fields[i, 1] = 1
        atom_fields[i, 2] = 2
        atom_fields[i, 3] = 1
        atom_fields[i, 4] = 1
        atom_fields[i, 5] = 1
        atom_fields[i, 6] = 1
    bond_pairs = np.zeros((1, 2), dtype=np.int32)
    bond_fields = np.zeros((1, 5), dtype=np.int16)
    bond_class = np.zeros(1, dtype=np.int64)
    spd = np.full((n, n), 16, dtype=np.int8)
    np.fill_diagonal(spd, 0)
    line_shared = np.full((1, 1), -1, dtype=np.int16)
    spd_line = np.zeros((1, 1), dtype=np.int8)
    return MolFeatures(
        z=z_arr,
        atom_class=ac,
        atom_fields=atom_fields,
        pos=np.asarray(pos_arr, dtype=np.float32),
        bond_pairs=bond_pairs,
        bond_fields=bond_fields,
        bond_class=bond_class,
        spd=spd,
        line_shared=line_shared,
        spd_line=spd_line,
    )


def embed_demol_single_rdkit_conformer_on_mol(
    mol: Any,
    *,
    seed: int = 42,
    mmff_relax: bool = True,
) -> tuple[np.ndarray, str]:
    """Embed a single RDKit 3D conformer on ``mol`` (in-place atom order) following DeMol / Uni-Mol.

    Strictly forbids multi-conformer MMFF energy screening/selection:
      1. Single deterministic ``AllChem.EmbedMolecule(mol, randomSeed=seed)`` (``num_confs=1``);
         if ``mmff_relax=True``, runs single-conformer ``AllChem.MMFFOptimizeMolecule(mol)``
         local relaxation without ranking or selecting across multiple conformers.
      2. Retry ``AllChem.EmbedMolecule(mol, maxAttempts=5000, randomSeed=seed)`` on failure.
      3. ``AllChem.Compute2DCoords(mol)`` planar fallback (zero dropped molecules).
    """
    from rdkit.Chem import AllChem

    n = int(mol.GetNumAtoms())
    mol.RemoveAllConformers()
    tier = "demol_single" if mmff_relax else "etkdg_single"
    try:
        res = int(AllChem.EmbedMolecule(mol, randomSeed=int(seed)))
        if res == 0:
            if mmff_relax:
                try:
                    AllChem.MMFFOptimizeMolecule(mol)
                except Exception:
                    pass
            return np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32), tier

        res_heavy = int(AllChem.EmbedMolecule(mol, maxAttempts=5000, randomSeed=int(seed)))
        if res_heavy == 0:
            tier = "demol_single_heavy" if mmff_relax else "etkdg_single_heavy"
            if mmff_relax:
                try:
                    AllChem.MMFFOptimizeMolecule(mol)
                except Exception:
                    pass
            return np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32), tier

        tier = "2d_fallback"
        AllChem.Compute2DCoords(mol)
        return np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32), tier
    except Exception:
        return np.zeros((n, 3), dtype=np.float32), "zero_fallback"


def generate_rdkit_demol_conformer(
    smiles: str,
    *,
    seed: int = 42,
    mmff_relax: bool = True,
) -> tuple[Any, np.ndarray, list[int], list[list[int]], str]:
    """Generate a single RDKit 3D conformer from ``smiles`` matching DeMol / Uni-Mol PCQM4Mv2 settings.

    Uses ``num_confs=1`` deterministic embedding and NEVER uses MMFF energy as a conformer
    screening/selection metric.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is not None:
            mol.UpdatePropertyCache(strict=False)
    if mol is None:
        mol = Chem.MolFromSmiles("C")
    mol = Chem.AddHs(mol)

    z_list = [int(a.GetAtomicNum()) for a in mol.GetAtoms()]
    bond_type_to_order = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
        Chem.BondType.AROMATIC: 4,
    }
    bonds = [
        [
            int(b.GetBeginAtomIdx()),
            int(b.GetEndAtomIdx()),
            int(bond_type_to_order.get(b.GetBondType(), 1)),
            1 if b.IsInRing() else 0,
        ]
        for b in mol.GetBonds()
    ]
    pos, tier = embed_demol_single_rdkit_conformer_on_mol(
        mol, seed=int(seed), mmff_relax=mmff_relax
    )
    return mol, pos, z_list, bonds, tier


def generate_rdkit_best_of_k_conformer(
    smiles: str,
    *,
    num_confs: int = 1,
    seed: int = 42,
    conformer_mode: str = "demol_single",
) -> tuple[Any, np.ndarray, list[int], list[list[int]], str]:
    """Generate RDKit 3D conformer from ``smiles`` (defaults to DeMol single-conformer, no MMFF screening)."""
    if conformer_mode == "demol_single" or (conformer_mode != "mmff_best_of_k" and int(num_confs) <= 1):
        return generate_rdkit_demol_conformer(
            smiles,
            seed=seed,
            mmff_relax=(conformer_mode != "etkdg_single"),
        )
    if conformer_mode == "etkdg_single":
        return generate_rdkit_demol_conformer(smiles, seed=seed, mmff_relax=False)
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is not None:
            mol.UpdatePropertyCache(strict=False)
    if mol is None:
        # Unparseable string fallback: dummy carbon atom at origin
        mol = Chem.MolFromSmiles("C")
    mol = Chem.AddHs(mol)
    n = mol.GetNumAtoms()

    z_list = [int(a.GetAtomicNum()) for a in mol.GetAtoms()]
    bond_type_to_order = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
        Chem.BondType.AROMATIC: 4,
    }
    bonds = [
        [
            int(b.GetBeginAtomIdx()),
            int(b.GetEndAtomIdx()),
            int(bond_type_to_order.get(b.GetBondType(), 1)),
            1 if b.IsInRing() else 0,
        ]
        for b in mol.GetBonds()
    ]

    tier = "mmff_best_of_k"
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useSmallRingTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=max(1, int(num_confs)), params=params))

    if not cids:
        tier = "random_coords_3d"
        params_rc = AllChem.ETKDGv3()
        params_rc.randomSeed = int(seed)
        params_rc.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=max(1, min(4, int(num_confs))), params=params_rc))

    best_cid: int | None = None
    if cids:
        best_cid = int(cids[0])
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol):
                res = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=200)
                valid_e = [
                    (float(e), cid)
                    for (not_conv, e), cid in zip(res, cids)
                    if np.isfinite(e)
                ]
                if valid_e:
                    best_cid = int(min(valid_e, key=lambda x: x[0])[1])
            elif AllChem.UFFHasAllMoleculeParams(mol):
                tier = "uff_best_of_k"
                res_u = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=200)
                valid_u = [
                    (float(e), cid)
                    for (not_conv, e), cid in zip(res_u, cids)
                    if np.isfinite(e)
                ]
                if valid_u:
                    best_cid = int(min(valid_u, key=lambda x: x[0])[1])
        except Exception:
            tier = "etkdg_unoptimized"

    if best_cid is not None:
        conf = mol.GetConformer(best_cid)
        pos = np.asarray(conf.GetPositions(), dtype=np.float32)
    else:
        tier = "2d_fallback"
        try:
            AllChem.Compute2DCoords(mol)
            pos = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
        except Exception:
            pos = np.zeros((n, 3), dtype=np.float32)

    return mol, pos, z_list, bonds, tier


def _smiles_worker(
    args: tuple[int, str, float | None, float, int, int, str],
) -> tuple[dict[str, Any], str]:
    mol_idx, smiles, raw_gap, gap_scale, num_confs, seed, conformer_mode = args
    eff_seed = int(seed) if conformer_mode != "mmff_best_of_k" else int(seed) + (mol_idx % 100_000)
    mol, pos, z_list, bonds, tier = generate_rdkit_best_of_k_conformer(
        smiles,
        num_confs=num_confs,
        seed=eff_seed,
        conformer_mode=conformer_mode,
    )
    if bonds:
        feats = featurize_from_record(z_list, pos, bonds, mol=mol, allow_no_rdkit=True)
        if feats is None:
            feats = _single_atom_fallback_features(z_list, pos)
    else:
        feats = _single_atom_fallback_features(z_list, pos)

    plan = build_inference_plan(
        z_list,
        feats.pos,
        bonds,
        atom_hybrid=feats.atom_fields[:, 4],
        mol=mol,
    )
    targets = np.full(N_TARGETS, np.nan, dtype=np.float64)
    if raw_gap is not None and np.isfinite(raw_gap):
        targets[GAP_TARGET_INDEX] = float(raw_gap) * gap_scale

    return {
        "feats": feats,
        "plan": plan,
        "targets": targets,
        "index": int(mol_idx),
    }, tier


def convert_smiles_split_to_cache(
    input_csv_or_jsonl: str,
    cache_out: str,
    plans_out: str,
    *,
    gap_unit: str = "ev",
    split_indices: list[int] | np.ndarray | None = None,
    split_file: str | None = None,
    split_key: str = "valid",
    smiles_col: str = "smiles",
    gap_col: str = "homolumogap",
    num_confs: int = 1,
    conformer_mode: str = "demol_single",
    workers: int = 1,
    limit: int | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Convert an official SMILES split (e.g. OGB-LSC PCQM4Mv2 ``valid`` / ``test-dev``) to cache + plans."""
    if conformer_mode not in ("demol_single", "etkdg_single", "mmff_best_of_k"):
        raise ValueError(
            f"conformer_mode must be 'demol_single', 'etkdg_single', or 'mmff_best_of_k', got {conformer_mode!r}"
        )
    if not rdkit_available():
        raise ImportError(
            "RDKit is required to generate 3D conformers from SMILES. "
            "Install via: pip install -e '.[rdkit]'"
        )
    if gap_unit not in ("ev", "ha"):
        raise ValueError(f"gap_unit must be 'ev' or 'ha', got {gap_unit!r}")
    gap_scale = EV_TO_MEV if gap_unit == "ev" else HA_TO_MEV

    selected_set: set[int] | None = None
    ordered_indices: list[int] | None = None
    if split_indices is not None:
        ordered_indices = [int(i) for i in split_indices]
        selected_set = set(ordered_indices)
    elif split_file is not None:
        low_sf = split_file.lower()
        if low_sf.endswith(".json"):
            with open(split_file, encoding="utf-8") as fh:
                sdict = json.load(fh)
            ordered_indices = [int(x) for x in sdict[split_key]]
        elif low_sf.endswith(".npz"):
            npz = np.load(split_file, allow_pickle=False)
            ordered_indices = [int(x) for x in npz[split_key].tolist()]
        elif low_sf.endswith((".pt", ".pth")):
            import torch

            sdict = torch.load(split_file, map_location="cpu")
            raw_ids = sdict[split_key]
            ordered_indices = [int(x) for x in (raw_ids.tolist() if hasattr(raw_ids, "tolist") else raw_ids)]
        else:
            arr = np.load(split_file)
            ordered_indices = [int(x) for x in arr.tolist()]
        selected_set = set(ordered_indices)

    raw_records: dict[int, tuple[str, float | None]] = {}
    opener = gzip.open if input_csv_or_jsonl.endswith(".gz") else open
    is_jsonl = ".jsonl" in input_csv_or_jsonl.lower()

    with opener(input_csv_or_jsonl, "rt", encoding="utf-8") as fh:
        if is_jsonl:
            for row_i, line in enumerate(fh):
                if not line.strip():
                    continue
                obj = json.loads(line)
                idx = int(obj.get("idx", obj.get("index", row_i)))
                if selected_set is not None and idx not in selected_set:
                    continue
                sm = str(obj[smiles_col])
                gp_raw = obj.get(gap_col, obj.get("gap"))
                gp = float(gp_raw) if (gp_raw is not None and str(gp_raw) != "") else None
                raw_records[idx] = (sm, gp)
                if selected_set is None and limit is not None and len(raw_records) >= limit:
                    break
        else:
            reader = csv.DictReader(fh)
            for row_i, row in enumerate(reader):
                idx = int(row["idx"]) if ("idx" in row and row["idx"] != "") else row_i
                if selected_set is not None and idx not in selected_set:
                    continue
                sm = str(row[smiles_col])
                gp_str = row.get(gap_col, row.get("gap", ""))
                gp = float(gp_str) if (gp_str is not None and str(gp_str).strip() not in ("", "nan", "NaN")) else None
                raw_records[idx] = (sm, gp)
                if selected_set is None and limit is not None and len(raw_records) >= limit:
                    break

    if ordered_indices is not None:
        final_order = [i for i in ordered_indices if i in raw_records]
        if limit is not None:
            final_order = final_order[:limit]
    else:
        final_order = list(raw_records.keys())

    jobs = [
        (idx, raw_records[idx][0], raw_records[idx][1], gap_scale, num_confs, seed, conformer_mode)
        for idx in final_order
    ]

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {}
    if workers > 1:
        with Pool(workers) as pool:
            for i, (row, tier) in enumerate(pool.imap(_smiles_worker, jobs, chunksize=32)):
                rows.append(row)
                tier_counts[tier] = tier_counts.get(tier, 0) + 1
                if verbose and (i + 1) % 5000 == 0:
                    print(f"[smiles-convert] {i + 1}/{len(jobs)} ({(i + 1) / max(1e-6, time.time() - t0):.1f}/s)", flush=True)
    else:
        for row, tier in map(_smiles_worker, jobs):
            rows.append(row)
            tier_counts[tier] = tier_counts.get(tier, 0) + 1

    write_cache(rows, cache_out)
    write_plans(rows, plans_out)
    # Mark split=1 (val) for valid or split=2 (test) for test-dev
    split_val = 2 if "test" in split_key.lower() else 1
    np.save(os.path.join(cache_out, "split.npy"), np.full(len(rows), split_val, dtype=np.int8))

    stats = {
        "input": os.path.abspath(input_csv_or_jsonl),
        "split_key": split_key,
        "n_molecules": len(rows),
        "num_confs": num_confs,
        "conformer_mode": conformer_mode,
        "tier_counts": tier_counts,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(cache_out, "smiles_convert_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    if verbose:
        print(f"[smiles-convert] done {len(rows)} molecules -> {cache_out} (tiers={tier_counts})", flush=True)
    return stats
