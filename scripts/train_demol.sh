#!/usr/bin/env bash
# Parameterized Track A (DeMol) closed-loop training launcher (single-GPU or torchrun DDP).
#
# Environment variables:
#   CACHE_DIR    Converted cache directory (default: data/pcq_pairs_cache)
#   PLANS_DIR    Converted plans directory (default: data/pcq_pairs_plans)
#   CONFIG_FILE  JSON config path (default: configs/demol_12L_d768.json)
#   OUT_DIR      Output directory (default: outputs/demol_run)
#   NPROC        Number of GPUs per node (default: 1; >1 launches via torchrun)
#   MASTER_PORT  DDP rendezvous port (default: 29573)
#   PYTHON_BIN   Python interpreter (default: python3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

CACHE_DIR="${CACHE_DIR:-data/pcq_pairs_cache}"
PLANS_DIR="${PLANS_DIR:-data/pcq_pairs_plans}"
CONFIG_FILE="${CONFIG_FILE:-${REPO_ROOT}/configs/demol_12L_d768.json}"
OUT_DIR="${OUT_DIR:-outputs/demol_run}"
NPROC="${NPROC:-1}"
MASTER_PORT="${MASTER_PORT:-29573}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

COMMON_ARGS=(
  train
  --track demol
  --config "${CONFIG_FILE}"
  --cache "${CACHE_DIR}"
  --plans "${PLANS_DIR}"
  --out-dir "${OUT_DIR}"
  "$@"
)

if (( NPROC > 1 )); then
  torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT}" \
    -m chemfix "${COMMON_ARGS[@]}"
else
  "${PYTHON_BIN}" -m chemfix "${COMMON_ARGS[@]}"
fi
