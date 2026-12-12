#!/usr/bin/env bash
# One-click zero-leakage & cross-dataset decontamination audit for chemfix.
#
# Checks raw paired JSONL(.gz) archives and converted binary caches under DATA_ROOT,
# exports PCQM4Mv2->M3D/QM9 decontaminated evaluation masks, and writes JSON + Markdown
# audit reports under OUT_DIR.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
DATASETS="${DATASETS:-qm9,m3d,pcq}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/outputs/leakage_audit}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${OUT_DIR}"

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/audit_zero_leakage.py" \
  --data-root "${DATA_ROOT}" \
  --datasets "${DATASETS}" \
  --out-json "${OUT_DIR}/leakage_audit.json" \
  --out-md "${OUT_DIR}/leakage_audit.md" \
  "$@"
