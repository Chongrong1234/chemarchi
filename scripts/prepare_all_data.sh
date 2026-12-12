#!/usr/bin/env bash
# One-click dataset download, shard merging, binary cache conversion, and validation.
#
# Handles QM9 (Hartree -> meV), PCQM4Mv2 (eV -> meV), and Molecule3D (7 shards, eV -> meV)
# from ModelScope dataset repo `Fenyan557/rdk` (or pre-downloaded local files).
#
# Environment variables:
#   DATA_ROOT        Root directory for raw pairs and converted caches (default: data)
#   MS_REPO          ModelScope dataset repository ID (default: Fenyan557/rdk)
#   DATASETS         Comma-separated datasets to prepare: pcq,m3d,qm9 (default: pcq,m3d,qm9)
#   WORKERS          Multiprocessing workers for `chemfix convert` (default: 16)
#   AUTO_DOWNLOAD    1 to auto-download missing raw files via modelscope CLI (default: 1)
#   FORCE_RECONVERT  1 to overwrite existing converted caches/plans (default: 0)
#   ALLOW_NO_RDKIT   1 to allow pure-NumPy fallback when RDKit is absent (default: 0)
#   PYTHON_BIN       Python interpreter (default: python3)
#   MODELSCOPE_BIN   ModelScope CLI binary (default: modelscope)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

DATA_ROOT="${DATA_ROOT:-data}"
MS_REPO="${MS_REPO:-Fenyan557/rdk}"
DATASETS="${DATASETS:-pcq,m3d,qm9}"
WORKERS="${WORKERS:-16}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"
FORCE_RECONVERT="${FORCE_RECONVERT:-0}"
ALLOW_NO_RDKIT="${ALLOW_NO_RDKIT:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODELSCOPE_BIN="${MODELSCOPE_BIN:-modelscope}"

download_from_modelscope() {
  local ds="$1"
  echo "== [download] Fetching ${ds}_pairs/* from ModelScope (${MS_REPO}) into ${DATA_ROOT} =="
  mkdir -p "${DATA_ROOT}"
  if command -v "${MODELSCOPE_BIN}" >/dev/null 2>&1; then
    "${MODELSCOPE_BIN}" download \
      --dataset "${MS_REPO}" \
      --include "${ds}_pairs/*" \
      --local_dir "${DATA_ROOT}"
  else
    "${PYTHON_BIN}" -m modelscope.cli.cli download \
      --dataset "${MS_REPO}" \
      --include "${ds}_pairs/*" \
      --local_dir "${DATA_ROOT}" || {
      echo "[ERROR] ModelScope CLI not found or authentication failed." >&2
      echo "        Install via: pip install -e '.[hub]'" >&2
      echo "        If ${MS_REPO} requires auth, run: modelscope login" >&2
      exit 1
    }
  fi
}

prepare_single_dataset() {
  local ds="$1"
  local gap_unit=""
  case "${ds}" in
    qm9) gap_unit="ha" ;;
    pcq|m3d) gap_unit="ev" ;;
    *)
      echo "[ERROR] Unknown dataset '${ds}'. Supported: pcq, m3d, qm9." >&2
      exit 1
      ;;
  esac

  local raw_dir="${DATA_ROOT}/${ds}_pairs"
  local raw_file="${raw_dir}/train.jsonl.gz"
  local cache_dir="${DATA_ROOT}/${ds}_pairs_cache"
  local plans_dir="${DATA_ROOT}/${ds}_pairs_plans"

  if [[ "${FORCE_RECONVERT}" != "1" && -f "${cache_dir}/index.npy" && -f "${plans_dir}/quad_atoms.npy" ]]; then
    echo "== [SKIP] ${ds}: converted cache & surgery plans already ready (${cache_dir}) =="
    return 0
  fi

  if [[ "${ds}" == "m3d" ]]; then
    # Molecule3D is stored on ModelScope as 7 gzip shards: train0.jsonl.gz .. train6.jsonl.gz.
    if [[ ! -f "${raw_file}" ]]; then
      shopt -s nullglob
      local shards=( "${raw_dir}"/train[0-9]*.jsonl.gz )
      shopt -u nullglob
      if (( ${#shards[@]} == 0 )) && [[ "${AUTO_DOWNLOAD}" == "1" ]]; then
        download_from_modelscope "m3d"
        shopt -s nullglob
        shards=( "${raw_dir}"/train[0-9]*.jsonl.gz )
        shopt -u nullglob
      fi
      if [[ ! -f "${raw_file}" ]] && (( ${#shards[@]} > 0 )); then
        mapfile -t sorted_shards < <(printf '%s\n' "${shards[@]}" | LC_ALL=C sort -V)
        echo "== [merge] Concatenating ${#sorted_shards[@]} M3D shards -> ${raw_file} =="
        cat "${sorted_shards[@]}" > "${raw_file}.tmp"
        mv -f "${raw_file}.tmp" "${raw_file}"
      fi
    fi
  else
    if [[ ! -f "${raw_file}" && "${AUTO_DOWNLOAD}" == "1" ]]; then
      download_from_modelscope "${ds}"
    fi
  fi

  if [[ ! -f "${raw_file}" ]]; then
    echo "[ERROR] Missing raw pairs file: ${raw_file}" >&2
    echo "        Set AUTO_DOWNLOAD=1 or place ${ds}_pairs/train.jsonl.gz under ${DATA_ROOT}/." >&2
    exit 1
  fi

  local conv_extra=()
  if [[ "${ALLOW_NO_RDKIT}" == "1" ]]; then
    conv_extra+=( --allow-no-rdkit )
  fi

  echo "== [convert] ${ds}: ${raw_file} -> ${cache_dir} + ${plans_dir} (unit=${gap_unit}, workers=${WORKERS}) =="
  "${PYTHON_BIN}" -m chemfix convert \
    --pairs "${raw_file}" \
    --cache-out "${cache_dir}" \
    --plans-out "${plans_dir}" \
    --gap-unit "${gap_unit}" \
    --workers "${WORKERS}" \
    --stats-out "${cache_dir}/convert_stats.json" \
    ${conv_extra[@]+"${conv_extra[@]}"}

  echo "== [validate] ${ds}: verifying binary integrity & SO(3) depth order =="
  "${PYTHON_BIN}" -m chemfix validate \
    --cache "${cache_dir}" \
    --plans "${plans_dir}"
}

IFS=',' read -r -a DS_LIST <<< "${DATASETS}"
for raw_ds in "${DS_LIST[@]}"; do
  ds="$(echo "${raw_ds}" | tr -d '[:space:]')"
  [[ -z "${ds}" ]] && continue
  prepare_single_dataset "${ds}"
done

echo "== [prepare_all_data] All requested datasets (${DATASETS}) are converted and validated. =="
