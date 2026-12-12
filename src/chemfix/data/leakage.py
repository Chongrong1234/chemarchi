"""Anti-leakage split mapping, topological deduplication, and cross-dataset decontamination.

Zero PyTorch dependency so all leakage audits run on login nodes or data-prep workers:
1. Exact GDB-9 raw SDF key (0..133,884) -> GotenNet/PyG filtered index (0..130,830)
   mapping via the 3,054 official ``uncharacterized`` records (marked ``split = -1``),
   eliminating train->test leakage when evaluating or warm-starting official GotenNet weights.
2. Deterministic multi-shard index disambiguation for concatenated shard archives
   (e.g. ``m3d_pairs/train0..6.jsonl.gz`` where per-shard ``key`` resets to 0).
3. Intra-dataset row, unique-ID, Weisfeiler-Lehman topological graph hash, SMILES,
   and Bemis-Murcko OOD scaffold zero-overlap verification.
4. Cross-dataset pretraining decontamination (e.g. ``PCQM4Mv2 train`` vs ``Molecule3D``
   and ``QM9`` evaluation splits), exporting boolean ``decontaminated_mask.npy`` masks
   for zero-leakage evaluation of PCQ-pretrained checkpoints (Uni-Mol+, DeMol).
"""

from __future__ import annotations

import glob
import gzip
import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..chem.features import compute_scaffold_key, rdkit_available
from ..constants import QM9_GOTEN_SEED, QM9_TRAIN_SIZE, QM9_VAL_SIZE
from .cache_io import close_mmap_dict, load_cache_arrays, make_goten_qm9_split, read_cache_row

QM9_RAW_GDB9_TOTAL: int = 133_885
QM9_FILTERED_GOTEN_TOTAL: int = 130_831
_BUNDLED_QM9_UNCHAR_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "qm9_uncharacterized.json",
)


@dataclass
class CacheLeakageReport:
    """Structured result of ``audit_cache_leakage``."""

    ok: bool
    cache_dir: str
    split_name: str
    n_total: int = 0
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    n_excluded: int = 0
    duplicate_index_ids: int = 0
    index_train_eval_overlap: int = 0
    wl_train_val_overlap: int = 0
    wl_train_test_overlap: int = 0
    scaffold_train_val_overlap: int = 0
    scaffold_train_test_overlap: int = 0
    scaffold_val_test_overlap: int = 0
    goten_train_in_val: int = 0
    goten_train_in_test: int = 0
    goten_uncharacterized_in_active: int = 0
    has_pos_dft_file: bool = False
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_qm9_uncharacterized_0based(path: str | None = None) -> np.ndarray:
    """Return sorted 0-based GDB-9 SDF indices (3,054 molecules) excluded by PyG/GotenNet."""
    src = path or _BUNDLED_QM9_UNCHAR_PATH
    if not os.path.isfile(src):
        raise FileNotFoundError(
            f"Bundled QM9 uncharacterized table missing at {src!r}."
        )
    with open(src, encoding="utf-8") as fh:
        payload = json.load(fh)
    arr = np.asarray(payload["skip_0based"], dtype=np.int64)
    return np.unique(arr)


def build_qm9_raw_to_goten_map(path: str | None = None) -> np.ndarray:
    """Build length-133,885 lookup array ``raw_gdb9_key -> goten_filtered_idx`` (``-1`` if skipped)."""
    skip = load_qm9_uncharacterized_0based(path)
    keep_mask = np.ones(QM9_RAW_GDB9_TOTAL, dtype=bool)
    valid_skip = skip[(skip >= 0) & (skip < QM9_RAW_GDB9_TOTAL)]
    keep_mask[valid_skip] = False
    mapping = np.full(QM9_RAW_GDB9_TOTAL, -1, dtype=np.int64)
    mapping[keep_mask] = np.arange(int(keep_mask.sum()), dtype=np.int64)
    return mapping


def resolve_qm9_goten_zero_leakage_split(
    mol_indices: Sequence[int] | np.ndarray,
    *,
    seed: int = QM9_GOTEN_SEED,
    force_raw_gdb9: bool = False,
) -> np.ndarray:
    """Assign ``split`` (``0=train, 1=val, 2=test, -1=excluded_uncharacterized``) with zero GotenNet leakage.

    Automatically distinguishes:
    - **Raw GDB-9 SDF keys** (``0..133,884``, where ``max(mol_indices) >= 130,831`` or
      ``force_raw_gdb9=True``, as in ``Fenyan557/rdk`` ``qm9_pairs``): maps through
      ``build_qm9_raw_to_goten_map()``, assigns ``-1`` to the 3,054 uncharacterized
      molecules so they never enter train/val/test, and indexes the exact ``seed=1``
      ``110,000 / 10,000 / 10,831`` GotenNet split for all characterized molecules.
    - **Post-filter GotenNet indices** (``0..130,830``): indexes ``make_goten_qm9_split(130_831)``
      directly.
    """
    idx_arr = np.asarray(mol_indices, dtype=np.int64)
    n = int(len(idx_arr))
    if n == 0:
        return np.zeros(0, dtype=np.int8)

    min_k = int(idx_arr.min())
    max_k = int(idx_arr.max())
    if min_k < 0 or max_k >= QM9_RAW_GDB9_TOTAL:
        raise ValueError(
            f"QM9 key out of valid GDB-9 range [0, {QM9_RAW_GDB9_TOTAL}): min={min_k}, max={max_k}"
        )

    ref_split = make_goten_qm9_split(
        QM9_FILTERED_GOTEN_TOTAL,
        seed=seed,
        train_size=QM9_TRAIN_SIZE,
        val_size=QM9_VAL_SIZE,
    )
    is_raw_gdb9 = force_raw_gdb9 or (max_k >= QM9_FILTERED_GOTEN_TOTAL)
    if is_raw_gdb9:
        raw_to_goten = build_qm9_raw_to_goten_map()
        goten_idx = raw_to_goten[idx_arr]
        out = np.full(n, -1, dtype=np.int8)
        valid = goten_idx >= 0
        out[valid] = ref_split[goten_idx[valid]]
        return out
    return ref_split[idx_arr].astype(np.int8)


def disambiguate_multishard_indices(
    raw_indices: Sequence[int] | np.ndarray,
    *,
    shard_stride: int = 1_000_000,
) -> tuple[np.ndarray, int]:
    """Ensure globally unique molecule IDs when concatenated shards reset per-shard ``key``.

    In ``m3d_pairs/train0..6.jsonl.gz``, each shard assigns ``key in [0, 334246]``.
    If duplicate IDs are present, we detect shard boundaries (where ``key`` drops below
    previous shard keys or collides with an already-seen ID in the current shard) and
    encode ``shard_id * shard_stride + raw_key`` (falling back to monotonic row index if
    any shard key >= ``shard_stride``).
    """
    arr = np.asarray(raw_indices, dtype=np.int64)
    n = int(len(arr))
    if n <= 1 or len(np.unique(arr)) == n:
        return arr.copy(), 1

    max_raw = int(arr.max())
    stride = max(int(shard_stride), max_raw + 1)
    out = np.empty(n, dtype=np.int64)
    shard_id = 0
    seen_in_shard: set[int] = set()
    prev_k = -1
    for i, k in enumerate(arr.tolist()):
        k_int = int(k)
        # In M3D shards, keys within a shard are locally grouped (e.g. 4-molecule blocks)
        # while a new shard resets near 0 after reaching ~334k, or repeats an already-seen key.
        if (k_int in seen_in_shard) or (prev_k > 50_000 and k_int < 1_000):
            shard_id += 1
            seen_in_shard.clear()
        seen_in_shard.add(k_int)
        prev_k = k_int
        out[i] = shard_id * stride + k_int

    if len(np.unique(out)) != n:
        return np.arange(n, dtype=np.int64), shard_id + 1
    return out, shard_id + 1


def compute_wl_topology_hash(
    z: np.ndarray,
    bond_pairs: np.ndarray,
    bond_class: np.ndarray | None = None,
    *,
    heavy_only: bool = True,
    n_iters: int = 4,
) -> str:
    """Compute a permutation-invariant Weisfeiler-Lehman molecular graph hash (zero RDKit/PyTorch)."""
    z_arr = np.asarray(z, dtype=np.int64)
    n = int(len(z_arr))
    if n == 0:
        return "empty"

    keep = (z_arr > 1) if (heavy_only and bool((z_arr > 1).any())) else np.ones(n, dtype=bool)
    active_nodes = np.flatnonzero(keep).tolist()
    node_set = set(active_nodes)

    adj: dict[int, list[tuple[int, int]]] = {u: [] for u in active_nodes}
    bp = np.asarray(bond_pairs, dtype=np.int64).reshape(-1, 2)
    bc = (
        np.asarray(bond_class, dtype=np.int64)
        if bond_class is not None and len(bond_class) == len(bp)
        else np.ones(len(bp), dtype=np.int64)
    )
    for idx_e in range(len(bp)):
        u, v = int(bp[idx_e, 0]), int(bp[idx_e, 1])
        if u in node_set and v in node_set:
            b_ord = int(bc[idx_e])
            adj[u].append((v, b_ord))
            adj[v].append((u, b_ord))

    labels: dict[int, str] = {
        u: f"{int(z_arr[u])}:{len(adj[u])}" for u in active_nodes
    }
    for _ in range(n_iters):
        nxt: dict[int, str] = {}
        for u in active_nodes:
            neigh_sig = ",".join(sorted(f"{b_ord}-{labels[v]}" for v, b_ord in adj[u]))
            raw = f"{labels[u]}|({neigh_sig})"
            nxt[u] = hashlib.blake2b(raw.encode("utf-8"), digest_size=8).hexdigest()
        labels = nxt

    graph_sig = "|".join(sorted(labels.values()))
    return hashlib.blake2b(graph_sig.encode("utf-8"), digest_size=12).hexdigest()


def canonicalize_constitution_smiles(smiles: str, *, use_rdkit: bool = True) -> str:
    """Normalize SMILES to achiral constitutional canonical form for cross-dataset leakage checks."""
    s = (smiles or "").strip()
    if not s:
        return ""
    if use_rdkit and rdkit_available():
        from rdkit import Chem

        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            return str(Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True))
    # Lightweight stereo-stripped fallback when RDKit is unavailable:
    # strips '/', '\\', '@', '[C@@H]'->'C', '[C@H]'->'C' only as best-effort string normalization.
    return s.replace("/", "").replace("\\", "").replace("@@", "").replace("@", "")


def audit_cache_leakage(
    cache_dir: str,
    *,
    split_name: str = "split",
    check_goten_qm9: bool = False,
    goten_raw_gdb9_keys: bool | None = None,
    strict_scaffold: bool = False,
    strict_topology_dedup: bool = False,
    sanitize_in_place: bool = False,
    verbose: bool = True,
) -> CacheLeakageReport:
    """Audit a converted ``*_cache`` directory for all split, scaffold, and GotenNet leakage vectors.

    When ``sanitize_in_place=True``, any ``val`` or ``test`` molecule whose WL topological
    graph hash matches a ``train`` molecule is masked to ``split = -1`` on disk so zero
    constitutional duplicates remain in evaluation splits.
    """
    ca = load_cache_arrays(cache_dir, split_name=split_name)
    failures: list[str] = []
    try:
        if "split" not in ca:
            return CacheLeakageReport(
                ok=False,
                cache_dir=cache_dir,
                split_name=split_name,
                failures=[f"Missing {split_name}.npy in {cache_dir}"],
            )

        split = np.asarray(ca["split"], dtype=np.int8).copy()
        indices = np.asarray(ca["index"], dtype=np.int64)
        n_total = int(len(split))

        tr_rows = np.flatnonzero(split == 0)
        va_rows = np.flatnonzero(split == 1)
        te_rows = np.flatnonzero(split == 2)
        ex_rows = np.flatnonzero(split < 0)

        dup_ids = n_total - int(len(np.unique(indices)))
        if dup_ids > 0:
            failures.append(
                f"index.npy contains {dup_ids} duplicate molecule IDs (multi-shard collision)"
            )

        tr_ids = set(indices[tr_rows].tolist())
        eval_ids = set(indices[va_rows].tolist()) | set(indices[te_rows].tolist())
        id_overlap = len(tr_ids & eval_ids)
        if id_overlap > 0:
            failures.append(f"index.npy train vs val/test ID overlap: {id_overlap}")

        # 1. GotenNet seed=1 exact zero-leakage check
        goten_tr_in_val = 0
        goten_tr_in_test = 0
        goten_unchar_active = 0
        if check_goten_qm9 and n_total > 0:
            is_raw = (
                bool(int(indices.max()) >= QM9_FILTERED_GOTEN_TOTAL)
                if goten_raw_gdb9_keys is None
                else bool(goten_raw_gdb9_keys)
            )
            ref_goten = resolve_qm9_goten_zero_leakage_split(
                indices, seed=QM9_GOTEN_SEED, force_raw_gdb9=is_raw
            )
            goten_unchar_active = int(((ref_goten < 0) & (split >= 0)).sum())
            goten_tr_in_val = int(((ref_goten == 0) & (split == 1)).sum())
            goten_tr_in_test = int(((ref_goten == 0) & (split == 2)).sum())
            if goten_unchar_active > 0:
                failures.append(
                    f"QM9 uncharacterized molecules active in train/val/test: {goten_unchar_active}"
                )
            if goten_tr_in_val > 0 or goten_tr_in_test > 0:
                failures.append(
                    f"GotenNet official seed=1 train leakage into val ({goten_tr_in_val}) / test ({goten_tr_in_test})"
                )

        # 2. Weisfeiler-Lehman topological graph hash & optional Bemis-Murcko scaffold audit
        need_scaf = strict_scaffold or ("scaffold" in split_name.lower())
        tr_wl: set[str] = set()
        scaf_sets: dict[int, set[str]] = {0: set(), 1: set(), 2: set()}

        for row in tr_rows.tolist():
            item = read_cache_row(ca, int(row))
            tr_wl.add(compute_wl_topology_hash(item["z"], item["bond_pairs"], item["bond_class"]))
            if need_scaf:
                bonds_3 = [
                    [int(u), int(v), int(c)]
                    for (u, v), c in zip(item["bond_pairs"].tolist(), item["bond_class"].tolist())
                ]
                scaf_sets[0].add(compute_scaffold_key(item["z"].tolist(), bonds_3))

        wl_val_hits: list[int] = []
        for row in va_rows.tolist():
            item = read_cache_row(ca, int(row))
            h = compute_wl_topology_hash(item["z"], item["bond_pairs"], item["bond_class"])
            if h in tr_wl:
                wl_val_hits.append(int(row))
            if need_scaf:
                bonds_3 = [
                    [int(u), int(v), int(c)]
                    for (u, v), c in zip(item["bond_pairs"].tolist(), item["bond_class"].tolist())
                ]
                scaf_sets[1].add(compute_scaffold_key(item["z"].tolist(), bonds_3))

        wl_test_hits: list[int] = []
        for row in te_rows.tolist():
            item = read_cache_row(ca, int(row))
            h = compute_wl_topology_hash(item["z"], item["bond_pairs"], item["bond_class"])
            if h in tr_wl:
                wl_test_hits.append(int(row))
            if need_scaf:
                bonds_3 = [
                    [int(u), int(v), int(c)]
                    for (u, v), c in zip(item["bond_pairs"].tolist(), item["bond_class"].tolist())
                ]
                scaf_sets[2].add(compute_scaffold_key(item["z"].tolist(), bonds_3))

        if sanitize_in_place and (wl_val_hits or wl_test_hits):
            for r_hit in (*wl_val_hits, *wl_test_hits):
                split[r_hit] = -1
            stem = split_name[:-4] if split_name.endswith(".npy") else split_name
            close_mmap_dict(ca)
            np.save(os.path.join(cache_dir, f"{stem}.npy"), split)
            va_rows = np.flatnonzero(split == 1)
            te_rows = np.flatnonzero(split == 2)
            ex_rows = np.flatnonzero(split < 0)
            wl_val_hits = []
            wl_test_hits = []

        total_unique_scaffolds = len(scaf_sets[0] | scaf_sets[1] | scaf_sets[2]) if need_scaf else 0
        degenerate_single_scaf = need_scaf and (0 < total_unique_scaffolds < 3)

        if strict_topology_dedup and not degenerate_single_scaf and (
            len(wl_val_hits) > 0 or len(wl_test_hits) > 0
        ):
            failures.append(
                f"Constitutional topology overlap between train and val ({len(wl_val_hits)}) / test ({len(wl_test_hits)})"
            )

        scaf_tv = len(scaf_sets[0] & scaf_sets[1]) if need_scaf else 0
        scaf_tt = len(scaf_sets[0] & scaf_sets[2]) if need_scaf else 0
        scaf_vt = len(scaf_sets[1] & scaf_sets[2]) if need_scaf else 0
        if need_scaf and not degenerate_single_scaf and (scaf_tv > 0 or scaf_tt > 0 or scaf_vt > 0):
            failures.append(
                f"Scaffold OOD overlap detected: train∩val={scaf_tv}, train∩test={scaf_tt}, val∩test={scaf_vt}"
            )

        has_pos_dft = os.path.isfile(os.path.join(cache_dir, "pos_dft.npy"))
        ok = len(failures) == 0
        rep = CacheLeakageReport(
            ok=ok,
            cache_dir=os.path.abspath(cache_dir),
            split_name=split_name,
            n_total=n_total,
            n_train=int(len(tr_rows)),
            n_val=int(len(va_rows)),
            n_test=int(len(te_rows)),
            n_excluded=int(len(ex_rows)),
            duplicate_index_ids=dup_ids,
            index_train_eval_overlap=id_overlap,
            wl_train_val_overlap=len(wl_val_hits),
            wl_train_test_overlap=len(wl_test_hits),
            scaffold_train_val_overlap=scaf_tv,
            scaffold_train_test_overlap=scaf_tt,
            scaffold_val_test_overlap=scaf_vt,
            goten_train_in_val=goten_tr_in_val,
            goten_train_in_test=goten_tr_in_test,
            goten_uncharacterized_in_active=goten_unchar_active,
            has_pos_dft_file=has_pos_dft,
            failures=failures,
        )
        if verbose:
            tag = "PASS" if ok else "FAIL"
            print(
                f"[audit-leakage:{split_name}] {cache_dir} -> {tag} "
                f"(train={rep.n_train}, val={rep.n_val}, test={rep.n_test}, excl={rep.n_excluded}, "
                f"dup_id={dup_ids}, wl_ov={rep.wl_train_val_overlap}/{rep.wl_train_test_overlap}, "
                f"scaf_ov={scaf_tv}/{scaf_tt}/{scaf_vt})",
                flush=True,
            )
            for msg in failures:
                print(f"  [LEAKAGE-FAIL] {msg}", flush=True)
        return rep
    finally:
        close_mmap_dict(ca)


def _iter_jsonl_key_smiles(
    paths: Iterable[str],
    *,
    limit: int | None = None,
    use_rdkit_canon: bool = False,
) -> Iterable[tuple[int, int, str]]:
    """Yield ``(shard_idx, raw_key, norm_smiles)`` rapidly from ``.jsonl`` / ``.jsonl.gz`` files."""
    emitted = 0
    for shard_i, path in enumerate(paths):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if limit is not None and emitted >= limit:
                    return
                s = line.strip()
                if not s:
                    continue
                # Fast prefix extraction without parsing heavy 'pos' / 'planes' arrays
                k_pos = s.find('"key":')
                sm_pos = s.find('"smiles":')
                if k_pos >= 0 and sm_pos >= 0:
                    k_end = s.find(",", k_pos)
                    raw_key = int(s[k_pos + 6 : k_end].strip())
                    q1 = s.find('"', sm_pos + 9)
                    q2 = s.find('"', q1 + 1)
                    raw_smi = s[q1 + 1 : q2] if (q1 >= 0 and q2 > q1) else ""
                else:
                    rec = json.loads(s)
                    raw_key = int(rec.get("key", rec.get("index", emitted)))
                    raw_smi = str(rec.get("smiles", ""))
                yield shard_i, raw_key, canonicalize_constitution_smiles(
                    raw_smi, use_rdkit=use_rdkit_canon
                )
                emitted += 1


def resolve_raw_pair_files(data_root: str, dataset: str) -> list[str]:
    """Locate ``train.jsonl.gz`` or ``train0..6.jsonl.gz`` shards under ``data_root``."""
    sub = os.path.join(data_root, f"{dataset}_pairs")
    merged = os.path.join(sub, "train.jsonl.gz")
    if os.path.isfile(merged):
        return [merged]
    plain = os.path.join(sub, "train.jsonl")
    if os.path.isfile(plain):
        return [plain]
    shards = sorted(
        glob.glob(os.path.join(sub, "train[0-9]*.jsonl.gz")),
        key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit()) or "0"),
    )
    return shards


def audit_raw_data_and_cross_leakage(
    data_root: str,
    *,
    datasets: Sequence[str] = ("qm9", "m3d", "pcq"),
    limit_per_dataset: int | None = None,
    use_rdkit_canon: bool = False,
    write_decontaminated_masks: bool = True,
    out_json: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream-audit raw ``data/*_pairs`` archives for key alignment & cross-dataset SMILES overlap.

    Specifically:
    1. Audits ``qm9_pairs`` raw GDB-9 keys against ``qm9_uncharacterized.json`` and GotenNet
       ``seed=1`` ``110k / 10k / 10,831`` splits (verifying 0% GotenNet train->val/test leakage).
    2. Audits ``m3d_pairs`` 7-shard key disambiguation and intra-dataset duplicate SMILES rate.
    3. Audits ``pcq_pairs`` train SMILES overlap against ``qm9_pairs`` and ``m3d_pairs`` (critical
       when transferring PCQM4Mv2-pretrained models such as ``Uni-Mol+`` or ``DeMol``), writing
       row-aligned ``pcq_decontaminated_mask.npy`` boolean masks (``True`` = NOT in PCQM4Mv2).
    """
    summary: dict[str, Any] = {
        "ok": True,
        "data_root": os.path.abspath(data_root),
        "use_rdkit_canon": bool(use_rdkit_canon and rdkit_available()),
        "datasets": {},
        "cross_dataset": {},
        "failures": [],
    }

    pcq_smiles_hashes: set[bytes] = set()
    pcq_train_split_hashes: set[bytes] = set()
    if "pcq" in datasets:
        pcq_files = resolve_raw_pair_files(data_root, "pcq")
        if pcq_files:
            pcq_keys: list[int] = []
            pcq_row_hashes: list[bytes] = []
            for _, rk, smi in _iter_jsonl_key_smiles(
                pcq_files, limit=limit_per_dataset, use_rdkit_canon=use_rdkit_canon
            ):
                pcq_keys.append(rk)
                h = hashlib.blake2b(smi.encode("utf-8"), digest_size=10).digest() if smi else b""
                pcq_row_hashes.append(h)
                if h:
                    pcq_smiles_hashes.add(h)
            n_pcq = len(pcq_keys)
            # Replicate default PCQ paired holdout split (73,257 val, remainder train)
            from .cache_io import resolve_dataset_split

            pcq_sp = resolve_dataset_split(n_pcq, split_mode="pcq", seed=42)
            for idx_i, sp_code in enumerate(pcq_sp.tolist()):
                if sp_code == 0 and pcq_row_hashes[idx_i]:
                    pcq_train_split_hashes.add(pcq_row_hashes[idx_i])
            pcq_val_in_tr = sum(
                1
                for idx_i, sp_code in enumerate(pcq_sp.tolist())
                if sp_code == 1 and pcq_row_hashes[idx_i] in pcq_train_split_hashes
            )
            summary["datasets"]["pcq"] = {
                "n_records": n_pcq,
                "n_unique_keys": int(len(set(pcq_keys))),
                "n_unique_smiles": len(pcq_smiles_hashes),
                "n_train_split": int((pcq_sp == 0).sum()),
                "n_paired_val_split": int((pcq_sp == 1).sum()),
                "paired_val_smiles_in_train": pcq_val_in_tr,
            }
            if verbose:
                print(
                    f"[raw-audit:pcq] n={n_pcq} unique_smiles={len(pcq_smiles_hashes)} "
                    f"paired_val_in_train_smiles={pcq_val_in_tr}",
                    flush=True,
                )

    if "qm9" in datasets:
        qm9_files = resolve_raw_pair_files(data_root, "qm9")
        if qm9_files:
            q_keys: list[int] = []
            q_hashes: list[bytes] = []
            for _, rk, smi in _iter_jsonl_key_smiles(
                qm9_files, limit=limit_per_dataset, use_rdkit_canon=use_rdkit_canon
            ):
                q_keys.append(rk)
                q_hashes.append(
                    hashlib.blake2b(smi.encode("utf-8"), digest_size=10).digest() if smi else b""
                )
            q_sp = resolve_qm9_goten_zero_leakage_split(
                q_keys, seed=QM9_GOTEN_SEED, force_raw_gdb9=True
            )
            ref_130k = make_goten_qm9_split(QM9_FILTERED_GOTEN_TOTAL, seed=QM9_GOTEN_SEED)
            raw_to_goten = build_qm9_raw_to_goten_map()
            g_idx = raw_to_goten[np.asarray(q_keys, dtype=np.int64)]
            leak_goten = int(
                ((g_idx >= 0) & (ref_130k[np.maximum(g_idx, 0)] == 0) & np.isin(q_sp, [1, 2])).sum()
            )
            if leak_goten > 0:
                summary["ok"] = False
                summary["failures"].append(f"QM9 GotenNet train->eval leakage: {leak_goten}")

            q_tr_set = {q_hashes[i] for i, s in enumerate(q_sp.tolist()) if s == 0 and q_hashes[i]}
            q_eval_ov = sum(
                1 for i, s in enumerate(q_sp.tolist()) if s in (1, 2) and q_hashes[i] in q_tr_set
            )
            q_info: dict[str, Any] = {
                "n_records": len(q_keys),
                "min_raw_key": int(min(q_keys)) if q_keys else -1,
                "max_raw_key": int(max(q_keys)) if q_keys else -1,
                "n_uncharacterized_excluded": int((q_sp < 0).sum()),
                "n_train": int((q_sp == 0).sum()),
                "n_val": int((q_sp == 1).sum()),
                "n_test": int((q_sp == 2).sum()),
                "goten_official_train_leak_into_eval": leak_goten,
                "intra_eval_smiles_in_train": q_eval_ov,
            }
            summary["datasets"]["qm9"] = q_info

            if pcq_smiles_hashes:
                decontam = np.asarray(
                    [not (h and h in pcq_smiles_hashes) for h in q_hashes], dtype=bool
                )
                n_test_tot = int((q_sp == 2).sum())
                n_test_clean = int(((q_sp == 2) & decontam).sum())
                summary["cross_dataset"]["pcq_vs_qm9"] = {
                    "qm9_total_in_pcq": int((~decontam).sum()),
                    "qm9_test_total": n_test_tot,
                    "qm9_test_in_pcq": n_test_tot - n_test_clean,
                    "qm9_test_decontaminated": n_test_clean,
                }
                if write_decontaminated_masks:
                    mask_p = os.path.join(data_root, "qm9_pairs", "pcq_decontaminated_mask.npy")
                    np.save(mask_p, decontam)
                    q_cache_dir = os.path.join(data_root, "qm9_pairs_cache")
                    if os.path.isdir(q_cache_dir):
                        idx_p = os.path.join(q_cache_dir, "index.npy")
                        if os.path.isfile(idx_p) and len(np.load(idx_p, mmap_mode="r")) == len(decontam):
                            np.save(os.path.join(q_cache_dir, "decontaminated_mask.npy"), decontam)
            if verbose:
                print(
                    f"[raw-audit:qm9] n={len(q_keys)} train={q_info['n_train']} "
                    f"val={q_info['n_val']} test={q_info['n_test']} "
                    f"unchar_excl={q_info['n_uncharacterized_excluded']} goten_leak={leak_goten}",
                    flush=True,
                )

    if "m3d" in datasets:
        m3d_files = resolve_raw_pair_files(data_root, "m3d")
        if m3d_files:
            m_raw_keys: list[int] = []
            m_hashes: list[bytes] = []
            for _, rk, smi in _iter_jsonl_key_smiles(
                m3d_files, limit=limit_per_dataset, use_rdkit_canon=use_rdkit_canon
            ):
                m_raw_keys.append(rk)
                m_hashes.append(
                    hashlib.blake2b(smi.encode("utf-8"), digest_size=10).digest() if smi else b""
                )
            disamb_ids, n_shards_det = disambiguate_multishard_indices(m_raw_keys)
            n_m3d = len(m_raw_keys)
            from .cache_io import resolve_dataset_split

            m_sp = resolve_dataset_split(n_m3d, split_mode="m3d_random", seed=42)
            m_tr_set = {m_hashes[i] for i, s in enumerate(m_sp.tolist()) if s == 0 and m_hashes[i]}
            m_val_ov = sum(
                1 for i, s in enumerate(m_sp.tolist()) if s == 1 and m_hashes[i] in m_tr_set
            )
            m_test_ov = sum(
                1 for i, s in enumerate(m_sp.tolist()) if s == 2 and m_hashes[i] in m_tr_set
            )
            m_info: dict[str, Any] = {
                "n_records": n_m3d,
                "n_raw_unique_keys": len(set(m_raw_keys)),
                "n_disambiguated_unique_keys": int(len(np.unique(disamb_ids))),
                "n_shards_detected": n_shards_det,
                "n_unique_smiles": len({h for h in m_hashes if h}),
                "n_train": int((m_sp == 0).sum()),
                "n_val": int((m_sp == 1).sum()),
                "n_test": int((m_sp == 2).sum()),
                "random_val_smiles_in_train": m_val_ov,
                "random_test_smiles_in_train": m_test_ov,
            }
            if int(len(np.unique(disamb_ids))) != n_m3d:
                summary["ok"] = False
                summary["failures"].append("M3D disambiguated IDs are still non-unique")
            summary["datasets"]["m3d"] = m_info

            if pcq_smiles_hashes:
                decontam_m = np.asarray(
                    [not (h and h in pcq_smiles_hashes) for h in m_hashes], dtype=bool
                )
                n_mtest = int((m_sp == 2).sum())
                n_mtest_clean = int(((m_sp == 2) & decontam_m).sum())
                summary["cross_dataset"]["pcq_vs_m3d"] = {
                    "m3d_total_in_pcq": int((~decontam_m).sum()),
                    "m3d_overlap_pct": round(float((~decontam_m).mean() * 100.0), 2) if n_m3d else 0.0,
                    "m3d_random_test_total": n_mtest,
                    "m3d_random_test_in_pcq": n_mtest - n_mtest_clean,
                    "m3d_random_test_decontaminated": n_mtest_clean,
                }
                if write_decontaminated_masks:
                    mask_mp = os.path.join(data_root, "m3d_pairs", "pcq_decontaminated_mask.npy")
                    np.save(mask_mp, decontam_m)
                    m_cache_dir = os.path.join(data_root, "m3d_pairs_cache")
                    if os.path.isdir(m_cache_dir):
                        idx_mp = os.path.join(m_cache_dir, "index.npy")
                        if os.path.isfile(idx_mp) and len(np.load(idx_mp, mmap_mode="r")) == len(decontam_m):
                            np.save(os.path.join(m_cache_dir, "decontaminated_mask.npy"), decontam_m)
            if verbose:
                cross_note = ""
                if "pcq_vs_m3d" in summary["cross_dataset"]:
                    cd = summary["cross_dataset"]["pcq_vs_m3d"]
                    cross_note = (
                        f" pcq_overlap={cd['m3d_total_in_pcq']} ({cd['m3d_overlap_pct']}%) "
                        f"clean_test={cd['m3d_random_test_decontaminated']}/{cd['m3d_random_test_total']}"
                    )
                print(
                    f"[raw-audit:m3d] n={n_m3d} shards={n_shards_det} "
                    f"unique_disamb_ids={m_info['n_disambiguated_unique_keys']}{cross_note}",
                    flush=True,
                )

    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary
