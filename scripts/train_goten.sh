#!/usr/bin/env bash
# Parameterized Track B (GotenNet) closed-loop launcher (single-GPU, single-node DDP, or multi-node DDP).
#
# Environment variables:
#   CACHE_DIR    Converted cache directory (default: data/m3d_pairs_cache)
#   PLANS_DIR    Converted plans directory (default: data/m3d_pairs_plans)
#   CONFIG_FILE  JSON config path (default: configs/goten_base.json)
#   OUT_DIR      Output directory (default: outputs/goten_run)
#   NPROC        GPUs per node (default: 1; >1 or NNODES>1 launches via torchrun)
#   NNODES       Total number of nodes (default: 1)
#   NODE_RANK    Rank of current node in 0..NNODES-1 (default: 0)
#   MASTER_ADDR  Master node IP/hostname (default: 127.0.0.1)
#   MASTER_PORT  DDP rendezvous port (default: 29574)
#   PYTHON_BIN   Python interpreter for single-GPU mode (default: python3)
#   TORCHRUN_BIN torchrun binary for DDP mode (default: torchrun)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

CACHE_DIR="${CACHE_DIR:-data/m3d_pairs_cache}"
PLANS_DIR="${PLANS_DIR:-data/m3d_pairs_plans}"
CONFIG_FILE="${CONFIG_FILE:-${REPO_ROOT}/configs/goten_base.json}"
OUT_DIR="${OUT_DIR:-outputs/goten_run}"
NPROC="${NPROC:-1}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29574}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"

COMMON_ARGS=(
  train
  --track goten
  --config "${CONFIG_FILE}"
  --cache "${CACHE_DIR}"
  --plans "${PLANS_DIR}"
  --out-dir "${OUT_DIR}"
  "$@"
)

if (( NPROC > 1 || NNODES > 1 )); then
  "${TORCHRUN_BIN}" \
    --nnodes="${NNODES}" \
    --node_rank="${NODE_RANK}" \
    --nproc_per_node="${NPROC}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    -m chemfix "${COMMON_ARGS[@]}"
else
  "${PYTHON_BIN}" -m chemfix "${COMMON_ARGS[@]}"
fi
