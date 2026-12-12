#!/usr/bin/env bash
# Parameterized Track B (GotenNet) closed-loop training launcher (single-GPU or torchrun DDP).
#
# Environment variables:
#   CACHE_DIR    Converted cache directory (default: data/m3d_pairs_cache)
#   PLANS_DIR    Converted plans directory (default: data/m3d_pairs_plans)
#   CONFIG_FILE  JSON config path (default: configs/goten_base.json)
#   OUT_DIR      Output directory (default: outputs/goten_run)
#   NPROC        Number of GPUs per node (default: 1; >1 launches via torchrun)
#   MASTER_PORT  DDP rendezvous port (default: 29574)
#   PYTHON_BIN   Python interpreter (default: python3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

CACHE_DIR="${CACHE_DIR:-data/m3d_pairs_cache}"
PLANS_DIR="${PLANS_DIR:-data/m3d_pairs_plans}"
CONFIG_FILE="${CONFIG_FILE:-${REPO_ROOT}/configs/goten_base.json}"
OUT_DIR="${OUT_DIR:-outputs/goten_run}"
NPROC="${NPROC:-1}"
MASTER_PORT="${MASTER_PORT:-29574}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

COMMON_ARGS=(
  train
  --track goten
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
