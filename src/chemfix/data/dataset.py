"""PyTorch Datasets, dense batch collation, and DDP-sharded DataLoader builders."""

from __future__ import annotations

import random
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data.distributed import DistributedSampler

from ..chem.dihedral import reconstruct_oracle_dft_pos_numpy
from ..chem.graph import pairwise_distances
from ..constants import ATOM_MASK_CUTOFF_ANGSTROM, N_TARGETS
from .cache_io import (
    close_mmap_dict,
    load_cache_arrays,
    load_plan_arrays,
    read_cache_row,
    read_plan_row,
)


def _resolve_split_stem(split_variant: str) -> str:
    v = split_variant.strip()
    low = v.lower()
    if low in ("", "default", "random", "split"):
        return "split"
    if low in ("scaffold", "m3d_scaffold", "split_scaffold"):
        return "split_scaffold"
    if low in ("internal_val", "paired_val", "split_internal_val"):
        return "split_internal_val"
    return v


class PairsDataset(Dataset[dict[str, Any]]):
    """Single-dataset memory-mapped reader yielding molecule features + surgery plan."""

    def __init__(
        self,
        cache_dir: str,
        plan_dir: str,
        split_ids: tuple[int, ...] = (0,),
        *,
        split_variant: str = "default",
        input_geom: str = "rdkit",
        subset_size: int = 0,
        subset_seed: int = 42,
        decontaminated_only: bool = False,
    ) -> None:
        super().__init__()
        if input_geom not in ("rdkit", "dft"):
            raise ValueError(f"input_geom must be 'rdkit' or 'dft', got {input_geom!r}")
        self.cache_dir = cache_dir
        self.plan_dir = plan_dir
        self.input_geom = input_geom
        self.split_stem = _resolve_split_stem(split_variant)
        self.arrays = load_cache_arrays(cache_dir, split_name=self.split_stem)
        self.plans = load_plan_arrays(plan_dir)

        n_cache = len(self.arrays["index"])
        n_planned = len(self.plans["n_atoms"])
        if n_planned != n_cache:
            raise ValueError(
                f"Plan count ({n_planned}) != cache count ({n_cache}) between "
                f"{plan_dir!r} and {cache_dir!r}."
            )
        if not np.array_equal(
            np.asarray(self.plans["n_atoms"]),
            np.diff(np.asarray(self.arrays["atom_offsets"])),
        ):
            raise ValueError(
                "Plan n_atoms does not match cache atom_offsets row-by-row."
            )

        if "split" in self.arrays:
            split = np.asarray(self.arrays["split"])
            mask = np.isin(split, np.asarray(split_ids, dtype=split.dtype))
            rows = np.flatnonzero(mask)
        else:
            rows = np.arange(n_cache, dtype=np.int64)

        if decontaminated_only:
            import os

            dec_path = os.path.join(cache_dir, "decontaminated_mask.npy")
            if not os.path.isfile(dec_path):
                raise FileNotFoundError(
                    f"decontaminated_only=True requires {dec_path!r}; run `chemfix audit-leakage` first."
                )
            dec_mask = np.asarray(np.load(dec_path, mmap_mode="r"), dtype=bool)
            if len(dec_mask) != n_cache:
                raise ValueError(
                    f"decontaminated_mask.npy length ({len(dec_mask)}) != cache size ({n_cache})."
                )
            rows = rows[dec_mask[rows]]

        if subset_size > 0 and len(rows) > subset_size:
            rng = np.random.default_rng(subset_seed)
            chosen = np.sort(rng.choice(len(rows), size=int(subset_size), replace=False))
            rows = rows[chosen]
        self.rows = rows

    def __len__(self) -> int:
        return int(self.rows.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = int(self.rows[idx])
        item = read_cache_row(self.arrays, row)
        plan = read_plan_row(self.plans, row)
        if self.input_geom == "dft":
            if "pos_dft" in item:
                item["pos"] = item["pos_dft"]
            else:
                item["pos"] = reconstruct_oracle_dft_pos_numpy(item["pos"], plan)
        item.pop("pos_dft", None)
        item["plan"] = plan
        return item

    def target_matrix(self) -> np.ndarray:
        """Return ``(N_split, N_TARGETS)`` float64 target array for zero-loss standardization."""
        return np.asarray(self.arrays["targets"], dtype=np.float64)[self.rows]

    def close(self) -> None:
        close_mmap_dict(self.arrays)
        close_mmap_dict(self.plans)


class DistributedEvalSampler(Sampler[int]):
    """Zero-padding, non-overlapping deterministic shard sampler for DDP evaluation.

    Unlike ``torch.utils.data.DistributedSampler(drop_last=False)``, which pads
    duplicate samples at the tail so every rank has equal length, this sampler
    assigns each evaluation sample ``i`` to exactly one rank (``i % world_size == rank``).
    Combined with ``all_reduce(SUM)`` over sufficient statistics, distributed
    evaluation matches single-process evaluation identically without duplicate bias.
    """

    def __init__(self, dataset_len: int, num_replicas: int = 1, rank: int = 0) -> None:
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not (0 <= rank < num_replicas):
            raise ValueError(f"rank {rank} out of range [0, {num_replicas})")
        self.dataset_len = int(dataset_len)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, self.dataset_len, self.num_replicas))

    def __len__(self) -> int:
        if self.rank >= self.dataset_len:
            return 0
        return (self.dataset_len - 1 - self.rank) // self.num_replicas + 1


def _seed_worker_factory(base_seed: int, rank: int):
    """Build deterministic rank- and worker-specific PRNG initializer."""
    offset = int(base_seed) + int(rank) * 100_000

    def _init_fn(worker_id: int) -> None:
        worker_seed = (offset + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_fn


def collate_molecules(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad ragged molecular graph items into dense tensors with structure-aware masks."""
    b = len(items)
    n_max = max(1, max(int(it["n"]) for it in items))
    m_max = max(1, max(int(it["m"]) for it in items))

    z = np.zeros((b, n_max), dtype=np.int64)
    atom_class = np.zeros((b, n_max), dtype=np.int64)
    atom_fields = np.zeros((b, n_max, 7), dtype=np.int64)
    atom_mask = np.zeros((b, n_max), dtype=bool)
    pos = np.zeros((b, n_max, 3), dtype=np.float32)
    spd = np.full((b, n_max, n_max), 16, dtype=np.int64)
    aa_mask = np.zeros((b, n_max, n_max), dtype=bool)
    bond_gt = np.zeros((b, n_max, n_max), dtype=bool)

    bond_idx = np.zeros((b, m_max, 2), dtype=np.int64)
    bond_fields = np.zeros((b, m_max, 5), dtype=np.int64)
    bond_class = np.zeros((b, m_max), dtype=np.int64)
    bond_mask = np.zeros((b, m_max), dtype=bool)
    spd_line = np.full((b, m_max, m_max), 16, dtype=np.int64)
    bb_mask = np.zeros((b, m_max, m_max), dtype=bool)
    ab_mask = np.zeros((b, n_max, m_max), dtype=bool)

    targets = np.full((b, N_TARGETS), np.nan, dtype=np.float64)
    mol_index = np.zeros(b, dtype=np.int64)

    for k, it in enumerate(items):
        n = int(it["n"])
        m = int(it["m"])
        mol_index[k] = int(it["index"])
        tgt = np.asarray(it["targets"], dtype=np.float64)
        targets[k, : min(N_TARGETS, tgt.shape[0])] = tgt[:N_TARGETS]

        if n > 0:
            z[k, :n] = it["z"]
            atom_class[k, :n] = it["atom_class"]
            atom_fields[k, :n] = it["atom_fields"]
            atom_mask[k, :n] = True
            pos[k, :n] = it["pos"]
            spd[k, :n, :n] = it["spd"]
            dist = pairwise_distances(it["pos"])
            aa_mask[k, :n, :n] = dist <= ATOM_MASK_CUTOFF_ANGSTROM
            np.fill_diagonal(aa_mask[k, :n, :n], True)

        if m > 0:
            pairs = it["bond_pairs"]
            bond_idx[k, :m] = pairs
            bond_fields[k, :m] = it["bond_fields"]
            bond_class[k, :m] = it["bond_class"]
            bond_mask[k, :m] = True
            spd_line[k, :m, :m] = it["spd_line"]

            # Bond-level structure-aware mask: line-graph adjacency + conjugated 2-hop + self
            line_adj = it["line_shared"] >= 0
            is_conj = it["bond_fields"][:, 1] == 2
            conj_adj = line_adj & (is_conj[:, None] & is_conj[None, :])
            conj_2hop = (conj_adj.astype(np.int32) @ conj_adj.astype(np.int32)) > 0
            bb = line_adj | conj_2hop
            np.fill_diagonal(bb, True)
            bb_mask[k, :m, :m] = bb

            for b_i in range(m):
                u, v = int(pairs[b_i, 0]), int(pairs[b_i, 1])
                bond_gt[k, u, v] = True
                bond_gt[k, v, u] = True
                aa_mask[k, u, v] = True
                aa_mask[k, v, u] = True
                ab_mask[k, u, b_i] = True
                ab_mask[k, v, b_i] = True

    def _t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr))

    return {
        "index": _t(mol_index),
        "z": _t(z),
        "atom_class": _t(atom_class),
        "atom_fields": _t(atom_fields),
        "atom_mask": _t(atom_mask),
        "pos": _t(pos),
        "spd": _t(spd),
        "aa_mask": _t(aa_mask),
        "bond_gt": _t(bond_gt),
        "bond_idx": _t(bond_idx),
        "bond_fields": _t(bond_fields),
        "bond_class": _t(bond_class),
        "bond_mask": _t(bond_mask),
        "spd_line": _t(spd_line),
        "bb_mask": _t(bb_mask),
        "ab_mask": _t(ab_mask),
        "targets": _t(targets),
    }


def collate_plans(plan_items: list[dict[str, Any]], n_max: int) -> dict[str, torch.Tensor]:
    """Pad ragged torsion/plane surgery plans into dense tensors."""
    b = len(plan_items)
    q_max = max(1, max(int(p["quad_atoms"].shape[0]) for p in plan_items))

    quads = np.zeros((b, q_max, 4), dtype=np.int64)
    quad_mask = np.zeros((b, q_max), dtype=bool)
    quad_sub = np.zeros((b, q_max, n_max), dtype=bool)
    quad_type = np.zeros((b, q_max), dtype=np.int64)      # 0 = PLANE_PAD
    quad_basin = np.full((b, q_max), -1, dtype=np.int64)  # -1 = unlabeled/padded
    quad_delta = np.zeros((b, q_max), dtype=np.float32)
    quad_ring = np.zeros((b, q_max), dtype=np.int64)
    quad_depth = np.zeros((b, q_max), dtype=np.int64)

    for k, p in enumerate(plan_items):
        n = int(p["n"])
        q = int(p["quad_atoms"].shape[0])
        if q > 0:
            quads[k, :q] = p["quad_atoms"]
            quad_mask[k, :q] = True
            quad_sub[k, :q, :n] = p["quad_sub"]
            quad_type[k, :q] = p["quad_type"]
            quad_basin[k, :q] = p["quad_basin"]
            quad_delta[k, :q] = p["quad_delta"]
            quad_ring[k, :q] = p["quad_ring"]
            quad_depth[k, :q] = p["quad_depth"]

    def _t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr))

    return {
        "quads": _t(quads),
        "quad_mask": _t(quad_mask),
        "quad_sub": _t(quad_sub),
        "quad_type": _t(quad_type),
        "quad_basin": _t(quad_basin),
        "quad_delta": _t(quad_delta),
        "quad_ring": _t(quad_ring),
        "quad_depth": _t(quad_depth),
    }


def collate_pairs(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate ``PairsDataset`` items into ``{**molecule_batch, 'plan': plan_batch}``."""
    batch = collate_molecules(items)
    n_max = int(batch["atom_mask"].shape[1])
    batch["plan"] = collate_plans([it["plan"] for it in items], n_max)
    return batch


def build_pairs_loaders(
    cache_dir: str,
    plan_dir: str,
    batch_size: int,
    *,
    num_workers: int = 0,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
    shard_eval: bool = True,
    split_variant: str = "default",
    input_geom: str = "rdkit",
    eval_input_geom: str | None = None,
    train_subset_size: int = 0,
    train_subset_seed: int | None = None,
    val_cache_dir: str | None = None,
    val_plan_dir: str | None = None,
    test_cache_dir: str | None = None,
    test_plan_dir: str | None = None,
    train_split_ids: tuple[int, ...] = (0,),
    val_split_ids: tuple[int, ...] = (1,),
    test_split_ids: tuple[int, ...] = (2,),
    decontaminated_eval_only: bool = False,
) -> tuple[dict[str, PairsDataset], dict[str, DataLoader[dict[str, Any]]]]:
    """Build single-dataset or external-split train/val/test DataLoaders with full DDP shard support.

    When ``val_cache_dir`` & ``val_plan_dir`` are provided (e.g. Official OGB-LSC PCQM4Mv2
    ``valid`` 73,545 SMILES cache), ``train`` uses 100% of ``cache_dir``'s training split
    while ``val`` evaluates on all molecules of ``val_cache_dir``.
    """
    sub_seed = seed if train_subset_seed is None else int(train_subset_seed)
    eff_eval_geom = input_geom if eval_input_geom is None else eval_input_geom
    train_ds = PairsDataset(
        cache_dir,
        plan_dir,
        split_ids=train_split_ids,
        split_variant=split_variant,
        input_geom=input_geom,
        subset_size=train_subset_size,
        subset_seed=sub_seed,
    )
    if val_cache_dir and val_plan_dir:
        val_ds = PairsDataset(
            val_cache_dir,
            val_plan_dir,
            split_ids=(0, 1, 2),
            input_geom="rdkit",
        )
    else:
        val_ds = PairsDataset(
            cache_dir,
            plan_dir,
            split_ids=val_split_ids,
            split_variant=split_variant,
            input_geom=eff_eval_geom,
            decontaminated_only=decontaminated_eval_only,
        )

    if test_cache_dir and test_plan_dir:
        test_ds = PairsDataset(
            test_cache_dir,
            test_plan_dir,
            split_ids=(0, 1, 2),
            input_geom="rdkit",
        )
    else:
        test_ds = PairsDataset(
            cache_dir,
            plan_dir,
            split_ids=test_split_ids,
            split_variant=split_variant,
            input_geom=eff_eval_geom,
            decontaminated_only=decontaminated_eval_only,
        )

    non_empty = next((ds for ds in (train_ds, val_ds, test_ds) if len(ds) > 0), train_ds)
    if len(train_ds) == 0:
        train_ds = non_empty
    if len(val_ds) == 0:
        val_ds = train_ds
    if len(test_ds) == 0:
        test_ds = val_ds

    datasets = {"train": train_ds, "val": val_ds, "test": test_ds}

    common_kwargs: dict[str, Any] = {
        "collate_fn": collate_pairs,
        "num_workers": num_workers,
    }
    if num_workers > 0:
        common_kwargs["persistent_workers"] = True
        common_kwargs["pin_memory"] = torch.cuda.is_available()
        common_kwargs["worker_init_fn"] = _seed_worker_factory(seed, rank)

    train_sampler: DistributedSampler[dict[str, Any]] | None = None
    generator: torch.Generator | None = None
    if world_size > 1:
        # Only drop tail samples if dataset has at least one sample per rank;
        # otherwise DistributedSampler pads to world_size so no rank is starved.
        sampler_drop_last = len(train_ds) >= world_size
        train_sampler = DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=sampler_drop_last,
        )
        per_rank_len = len(train_sampler)
    else:
        generator = torch.Generator()
        generator.manual_seed(seed)
        per_rank_len = len(train_ds)

    loader_drop_last = per_rank_len >= batch_size

    val_sampler = (
        DistributedEvalSampler(len(val_ds), num_replicas=world_size, rank=rank)
        if (world_size > 1 and shard_eval)
        else None
    )
    test_sampler = (
        DistributedEvalSampler(len(test_ds), num_replicas=world_size, rank=rank)
        if (world_size > 1 and shard_eval)
        else None
    )

    loaders: dict[str, DataLoader[dict[str, Any]]] = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(train_sampler is None and len(train_ds) > 0),
            sampler=train_sampler,
            generator=generator,
            drop_last=loader_drop_last,
            **common_kwargs,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            sampler=val_sampler,
            **common_kwargs,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            sampler=test_sampler,
            **common_kwargs,
        ),
    }
    return datasets, loaders


def cycling_loader(
    loader: DataLoader[dict[str, Any]],
    *,
    start_epoch: int = 0,
) -> Iterator[dict[str, Any]]:
    """Infinite step-driven iterator advancing ``DistributedSampler.set_epoch``."""
    sampler = getattr(loader, "sampler", None)
    epoch = max(0, int(start_epoch))
    while True:
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        yielded = 0
        for batch in loader:
            yielded += 1
            yield batch
        if yielded == 0:
            raise ValueError(
                "Training DataLoader yielded 0 batches in an epoch. "
                "Ensure dataset size >= world_size and check batch_size / drop_last."
            )
        epoch += 1
