#!/usr/bin/env bash
# One-click paired-conformation dataset download, shard merging, binary cache conversion, and validation.
#
# Operates on paired (RDKit <-> DFT) JSONL(.gz) datasets, unifying ALL three benchmarks onto
# DeMol (ICLR 2026) PCQM4Mv2 single-conformer RDKit protocol (`--rdkit-conformer-mode demol_single`,
# `seed=42, num_confs=1`, ZERO multi-conformer MMFF energy screening) and materializing `pos_dft.npy`
# for DFT-train -> single-conformer RDKit-eval baselines:
#   - pcq_pairs : eV -> meV, 73,257 paired val holdout (or pcq_official 100% 3,378,606 train)
#   - m3d_pairs : 7 shards, eV -> meV, official Molecule3D 60%/20%/20% (6:2:2) Random + Bemis-Murcko Scaffold splits
#   - qm9_pairs : Hartree -> meV, GotenNet/TorchMD-NET official 110k/10k/10.8k (seed=1, key-aligned) split
#
# Environment variables:
#   DATA_ROOT        Root directory for raw pairs and converted caches (default: data)
#   MS_REPO          ModelScope dataset repository ID (default: Fenyan557/rdk)
#   DATASETS         Comma-separated datasets to prepare: pcq,m3d,qm9 (default: pcq,m3d,qm9)
#   WORKERS          Multiprocessing workers for `chemfix convert` (default: 16)
#   QM9_SPLIT_MODE   QM9 split protocol: qm9_goten | qm9 | record | file (default: qm9_goten)
#   PCQ_SPLIT_MODE   PCQ split protocol: pcq | pcq_official | record | file (default: pcq)
#   M3D_SPLIT_MODE   M3D split protocol: m3d_random | record | file (default: m3d_random)
#   QM9_SPLIT_FILE   Optional official GotenNet splits.npz / .json path for QM9
#   M3D_SPLIT_FILE   Optional official Molecule3D random_split_inds.json path
#   SAVE_ORACLE_POS          1 to materialize pos_dft.npy on disk across all datasets (default: 1)
#   RDKIT_CONFORMER_MODE     Unified RDKit conformer mode across PCQ/M3D/QM9: demol_single (default, DeMol/PCQ single-conformer, no MMFF screening) | etkdg_single | recorded
#   PCQ_RDKIT_CONFORMER_MODE Optional PCQ override of RDKIT_CONFORMER_MODE (default: inherits RDKIT_CONFORMER_MODE)
#   M3D_RDKIT_CONFORMER_MODE Optional M3D override of RDKIT_CONFORMER_MODE (default: inherits RDKIT_CONFORMER_MODE)
#   QM9_RDKIT_CONFORMER_MODE Optional QM9 override of RDKIT_CONFORMER_MODE (default: inherits RDKIT_CONFORMER_MODE)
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
QM9_SPLIT_MODE="${QM9_SPLIT_MODE:-qm9_goten}"
PCQ_SPLIT_MODE="${PCQ_SPLIT_MODE:-pcq}"
M3D_SPLIT_MODE="${M3D_SPLIT_MODE:-m3d_random}"
QM9_SPLIT_FILE="${QM9_SPLIT_FILE:-}"
M3D_SPLIT_FILE="${M3D_SPLIT_FILE:-}"
SAVE_ORACLE_POS="${SAVE_ORACLE_POS:-1}"
PCQ_SAVE_ORACLE_POS="${PCQ_SAVE_ORACLE_POS:-${SAVE_ORACLE_POS}}"
M3D_SAVE_ORACLE_POS="${M3D_SAVE_ORACLE_POS:-${SAVE_ORACLE_POS}}"
QM9_SAVE_ORACLE_POS="${QM9_SAVE_ORACLE_POS:-${SAVE_ORACLE_POS}}"
RDKIT_CONFORMER_MODE="${RDKIT_CONFORMER_MODE:-demol_single}"
PCQ_RDKIT_CONFORMER_MODE="${PCQ_RDKIT_CONFORMER_MODE:-${RDKIT_CONFORMER_MODE}}"
M3D_RDKIT_CONFORMER_MODE="${M3D_RDKIT_CONFORMER_MODE:-${RDKIT_CONFORMER_MODE}}"
QM9_RDKIT_CONFORMER_MODE="${QM9_RDKIT_CONFORMER_MODE:-${RDKIT_CONFORMER_MODE}}"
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
  local split_flags=()
  case "${ds}" in
    qm9)
      gap_unit="ha"
      if [[ -n "${QM9_SPLIT_FILE}" ]]; then
        split_flags+=( --split-mode file --split-file "${QM9_SPLIT_FILE}" )
      else
        split_flags+=( --split-mode "${QM9_SPLIT_MODE}" )
      fi
      ;;
    pcq)
      gap_unit="ev"
      split_flags+=( --split-mode "${PCQ_SPLIT_MODE}" )
      if [[ "${PCQ_SPLIT_MODE}" == "pcq_official" ]]; then
        split_flags+=( --also-internal-val )
      fi
      ;;
    m3d)
      gap_unit="ev"
      if [[ -n "${M3D_SPLIT_FILE}" ]]; then
        split_flags+=( --split-mode file --split-file "${M3D_SPLIT_FILE}" --also-scaffold-split )
      else
        split_flags+=( --split-mode "${M3D_SPLIT_MODE}" --also-scaffold-split )
      fi
      ;;
    *)
      echo "[ERROR] Unknown dataset '${ds}'. Supported: pcq, m3d, qm9." >&2
      exit 1
      ;;
  esac

  local raw_dir="${DATA_ROOT}/${ds}_pairs"
  local raw_file="${raw_dir}/train.jsonl.gz"
  local cache_dir="${DATA_ROOT}/${ds}_pairs_cache"
  local plans_dir="${DATA_ROOT}/${ds}_pairs_plans"

  local eff_conf_mode="${RDKIT_CONFORMER_MODE}"
  case "${ds}" in
    pcq) eff_conf_mode="${PCQ_RDKIT_CONFORMER_MODE}" ;;
    m3d) eff_conf_mode="${M3D_RDKIT_CONFORMER_MODE}" ;;
    qm9) eff_conf_mode="${QM9_RDKIT_CONFORMER_MODE}" ;;
  esac

  local need_oracle="0"
  if [[ ( "${ds}" == "pcq" && "${PCQ_SAVE_ORACLE_POS}" == "1" ) || ( "${ds}" == "m3d" && "${M3D_SAVE_ORACLE_POS}" == "1" ) || ( "${ds}" == "qm9" && "${QM9_SAVE_ORACLE_POS}" == "1" ) ]]; then
    need_oracle="1"
  fi

  if [[ "${FORCE_RECONVERT}" != "1" && -f "${cache_dir}/index.npy" && -f "${plans_dir}/quad_atoms.npy" ]]; then
    local cache_ready="1"
    if [[ "${ds}" == "m3d" && ! -f "${cache_dir}/split_scaffold.npy" ]]; then
      cache_ready="0"
    fi
    if [[ "${need_oracle}" == "1" && ! -f "${cache_dir}/pos_dft.npy" ]]; then
      cache_ready="0"
    fi
    if [[ "${eff_conf_mode}" != "recorded" ]]; then
      if [[ ! -f "${cache_dir}/convert_stats.json" ]] || ! grep -q "\"rdkit_conformer_mode\": \"${eff_conf_mode}\"" "${cache_dir}/convert_stats.json"; then
        echo "== [UPGRADE] ${ds}: existing cache was not built with rdkit_conformer_mode=${eff_conf_mode}; reconverting =="
        cache_ready="0"
      fi
    fi
    if [[ "${cache_ready}" == "1" ]]; then
      echo "== [SKIP] ${ds}: converted cache & surgery plans already ready (${cache_dir}, mode=${eff_conf_mode}) =="
      return 0
    fi
  fi

  if [[ "${ds}" == "m3d" ]]; then
    # Molecule3D paired dataset is stored on ModelScope as 7 gzip shards: train0.jsonl.gz .. train6.jsonl.gz.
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

  if [[ "${ds}" == "qm9" && ! -f "${raw_dir}/qm9_all_targets.npz" && "${AUTO_DOWNLOAD}" == "1" ]]; then
    echo "== [complete-targets] Fetching & verifying all 12 QM9 property tasks =="
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/complete_dataset_targets.py" --data-root "${DATA_ROOT}" --skip-m3d
  fi
  if [[ "${ds}" == "m3d" && ! -f "${raw_dir}/m3d_all_targets.npz" && "${AUTO_DOWNLOAD}" == "1" ]]; then
    echo "== [complete-targets] Fetching & verifying all 4 Molecule3D property tasks =="
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/complete_dataset_targets.py" --data-root "${DATA_ROOT}" --skip-qm9
  fi

  local conv_extra=( --rdkit-conformer-mode "${eff_conf_mode}" )
  if [[ "${ALLOW_NO_RDKIT}" == "1" ]]; then
    conv_extra+=( --allow-no-rdkit )
  fi
  if [[ "${need_oracle}" == "1" ]]; then
    conv_extra+=( --save-oracle-pos )
  fi

  echo "== [convert] ${ds}: ${raw_file} -> ${cache_dir} + ${plans_dir} (unit=${gap_unit}, mode=${eff_conf_mode}, workers=${WORKERS}) =="
  "${PYTHON_BIN}" -m chemfix convert \
    --pairs "${raw_file}" \
    --cache-out "${cache_dir}" \
    --plans-out "${plans_dir}" \
    --gap-unit "${gap_unit}" \
    --workers "${WORKERS}" \
    --stats-out "${cache_dir}/convert_stats.json" \
    ${split_flags[@]+"${split_flags[@]}"} \
    ${conv_extra[@]+"${conv_extra[@]}"}

  echo "== [validate] ${ds}: verifying binary integrity & SO(3) depth order =="
  "${PYTHON_BIN}" -m chemfix validate \
    --cache "${cache_dir}" \
    --plans "${plans_dir}"

  echo "== [audit-leakage] ${ds}: verifying split disjointness & zero leakage =="
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/audit_zero_leakage.py" \
    --data-root "${DATA_ROOT}" \
    --datasets "${ds}" \
    --skip-raw
}

IFS=',' read -r -a DS_LIST <<< "${DATASETS}"
for raw_ds in "${DS_LIST[@]}"; do
  ds="$(echo "${raw_ds}" | tr -d '[:space:]')"
  [[ -z "${ds}" ]] && continue
  prepare_single_dataset "${ds}"
done

if [[ ",${DATASETS}," == *",pcq,"* ]] && { [[ ",${DATASETS}," == *",m3d,"* ]] || [[ ",${DATASETS}," == *",qm9,"* ]]; }; then
  echo "== [cross-decontamination] Building PCQM4Mv2 -> M3D/QM9 zero-leakage evaluation masks =="
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/audit_zero_leakage.py" \
    --data-root "${DATA_ROOT}" \
    --datasets "${DATASETS}" \
    --out-json "${DATA_ROOT}/leakage_audit.json" \
    --out-md "${DATA_ROOT}/leakage_audit.md"
fi

echo "== [prepare_all_data] All requested datasets (${DATASETS}) are converted and validated. =="
