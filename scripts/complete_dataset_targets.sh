#!/usr/bin/env bash
# One-click multi-task property label supplementation after pulling ModelScope `Fenyan557/rdk`.
#
# Why needed:
#   The raw paired conformation archives on ModelScope (`qm9_pairs`, `m3d_pairs`, `pcq_pairs`)
#   only store the single property `gap`. Before (or after) running `chemfix convert`, run this
#   script to fetch, verify, and align all remaining official benchmark property labels:
#     - QM9        -> `data/qm9_pairs/qm9_all_targets.npz` (all 12 tasks, atomref-subtracted)
#                     + `data/qm9_pairs/qm9_uncharacterized.json` (3,054 excluded molecules)
#     - Molecule3D -> `data/m3d_pairs/m3d_all_targets.npz` (all 4 tasks: mu, homo, lumo, gap;
#                     streamed via HTTP-Range columnar Parquet reads, ~150 MB download)
#     - PCQM4Mv2   -> 1 official task (`gap`, already 100% present in `pcq_pairs/train.jsonl.gz`)
#
#   If `*_pairs_cache/targets.npy` has already been converted, this script automatically
#   backfills the supplemented multi-task targets into `targets.npy` in place!
#
# Environment variables:
#   DATA_ROOT         Root directory containing `*_pairs/` (default: data)
#   DATASETS          Comma-separated datasets to supplement: qm9,m3d (default: qm9,m3d)
#   WORKERS           Parallel shard threads for Molecule3D HTTP-Range reads (default: 7)
#   FORCE             1 to force re-downloading & rebuilding `*_all_targets.npz` (default: 0)
#   BACKFILL_CACHES   1 to auto-backfill existing `*_pairs_cache/targets.npy` (default: 1)
#   PYTHON_BIN        Python interpreter (default: python3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
DATASETS="${DATASETS:-qm9,m3d}"
WORKERS="${WORKERS:-7}"
FORCE="${FORCE:-0}"
BACKFILL_CACHES="${BACKFILL_CACHES:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

FLAGS=(
  --data-root "${DATA_ROOT}"
  --datasets "${DATASETS}"
  --workers "${WORKERS}"
)

if [[ "${FORCE}" == "1" ]]; then
  FLAGS+=( --force )
fi

if [[ "${BACKFILL_CACHES}" != "1" ]]; then
  FLAGS+=( --no-backfill-caches )
fi

if [[ ",${DATASETS}," == *",m3d,"* ]] && [[ "${FORCE}" == "1" || ! -f "${DATA_ROOT}/m3d_pairs/m3d_all_targets.npz" ]]; then
  if ! "${PYTHON_BIN}" -c "import requests, pyarrow" >/dev/null 2>&1; then
    echo "[ERROR] Supplementing Molecule3D 4-task labels via HTTP-Range Parquet requires 'requests' and 'pyarrow'." >&2
    echo "        Install them with: ${PYTHON_BIN} -m pip install requests pyarrow" >&2
    exit 1
  fi
fi

echo "== [supplement-labels] Completing multi-task labels for DATASETS=${DATASETS} under ${DATA_ROOT} =="
"${PYTHON_BIN}" "${REPO_ROOT}/scripts/complete_dataset_targets.py" "${FLAGS[@]}" "$@"
echo "== [supplement-labels] Done. Manifest written to ${DATA_ROOT}/multitask_labels_manifest.json =="
