#!/usr/bin/env bash
# Parameterized pairs JSONL(.gz) -> binary cache + surgery plans conversion & validation.
#
# Environment variables:
#   PAIRS_FILE   Input pairs JSONL(.gz) path (required, or $1)
#   GAP_UNIT     Gap physical unit: "ha" (QM9) or "ev" (PCQ / M3D) (default: "ev", or $2)
#   CACHE_OUT    Output cache directory (default: data/<stem>_cache)
#   PLANS_OUT    Output surgery plans directory (default: data/<stem>_plans)
#   WORKERS      Multiprocessing worker count (default: 16)
#   PYTHON_BIN   Python interpreter (default: python3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

PAIRS_FILE="${1:-${PAIRS_FILE:-}}"
GAP_UNIT="${2:-${GAP_UNIT:-ev}}"
WORKERS="${WORKERS:-16}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -z "${PAIRS_FILE}" ]]; then
  echo "Usage: $0 <pairs.jsonl.gz> [ha|ev]" >&2
  exit 1
fi

DATASET_NAME="$(basename "$(dirname "${PAIRS_FILE}")")"
CACHE_OUT="${CACHE_OUT:-data/${DATASET_NAME}_cache}"
PLANS_OUT="${PLANS_OUT:-data/${DATASET_NAME}_plans}"

SPLIT_FLAGS=()
if [[ -n "${SPLIT_MODE:-}" ]]; then
  SPLIT_FLAGS+=( --split-mode "${SPLIT_MODE}" )
else
  case "${DATASET_NAME}" in
    *qm9*) SPLIT_FLAGS+=( --split-mode qm9_goten --save-oracle-pos --rdkit-conformer-mode "${QM9_RDKIT_CONFORMER_MODE:-${RDKIT_CONFORMER_MODE:-demol_single}}" ) ;;
    *pcq*) SPLIT_FLAGS+=( --split-mode pcq --save-oracle-pos --rdkit-conformer-mode "${PCQ_RDKIT_CONFORMER_MODE:-${RDKIT_CONFORMER_MODE:-demol_single}}" ) ;;
    *m3d*) SPLIT_FLAGS+=( --split-mode m3d_random --also-scaffold-split --save-oracle-pos --rdkit-conformer-mode "${M3D_RDKIT_CONFORMER_MODE:-${RDKIT_CONFORMER_MODE:-demol_single}}" ) ;;
    *)     SPLIT_FLAGS+=( --split-mode auto --rdkit-conformer-mode "${RDKIT_CONFORMER_MODE:-demol_single}" ) ;;
  esac
fi

echo "== Converting ${PAIRS_FILE} (gap_unit=${GAP_UNIT}, workers=${WORKERS}) =="
"${PYTHON_BIN}" -m chemfix convert \
  --pairs "${PAIRS_FILE}" \
  --cache-out "${CACHE_OUT}" \
  --plans-out "${PLANS_OUT}" \
  --gap-unit "${GAP_UNIT}" \
  --workers "${WORKERS}" \
  ${SPLIT_FLAGS[@]+"${SPLIT_FLAGS[@]}"} \
  "${@:3}"

echo "== Validating ${CACHE_OUT} + ${PLANS_OUT} =="
"${PYTHON_BIN}" -m chemfix validate \
  --cache "${CACHE_OUT}" \
  --plans "${PLANS_OUT}"
