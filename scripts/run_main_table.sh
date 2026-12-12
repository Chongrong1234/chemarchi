#!/usr/bin/env bash
# One-Click Full Experiment Suite & Automated Main Table Generator.
#
# End-to-end pipeline:
#   1. Auto-prepares/validates required datasets (or synthesizes data if QUICK_TEST=1)
#   2. Runs pre-flight closed-loop smoke self-tests (single-GPU or torchrun DDP)
#   3. Executes Table 1 Main Experiment pairs (R=0 baseline + R=3 closed-loop main arm)
#      sequentially or concurrently on split GPUs (CONCURRENT_BASELINE=1, v4.4 protocol),
#      with automatic checkpoint resume and live incremental table updates
#   4. Optionally runs Table 2 Mechanism Ablation arms (WITH_ABLATIONS=1)
#   5. Renders formatted Main & Ablation Tables to:
#        <EXP_ROOT>/main_table.md
#        <EXP_ROOT>/main_table.csv
#        <EXP_ROOT>/main_table.json
#
# Common usage examples:
#   # 1) Single-node 8-GPU DDP full Main Table (Table 1):
#   NPROC=8 bash scripts/run_main_table.sh
#
#   # 2) Full Main Table + Table 2 Mechanism Ablations:
#   NPROC=8 WITH_ABLATIONS=1 bash scripts/run_main_table.sh
#
#   # 3) v4.4 Concurrent R=0 || R=3 split-GPU mode (e.g. 2 GPUs R=0 + 6 GPUs R=3, same global batch 768):
#   CONCURRENT_BASELINE=1 DEVICES_R0="0,1" DEVICES_R3="2,3,4,5,6,7" GLOBAL_BATCH_SIZE=768 \
#     bash scripts/run_main_table.sh
#
#   # 4) 10-second synthetic end-to-end pipeline & table generation verification (no dataset needed):
#   QUICK_TEST=1 WITH_ABLATIONS=1 bash scripts/run_main_table.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# --- Suite & directory options ---
EXP_ROOT="${EXP_ROOT:-outputs/main_table_suite}"
DATA_ROOT="${DATA_ROOT:-data}"
MATRIX_PAIRS="${MATRIX_PAIRS:-demol:pcq,goten:m3d,demol:qm9,goten:qm9}"
TRACKS="${TRACKS:-demol,goten}"
DATASETS="${DATASETS:-pcq,m3d,qm9}"

WITH_ABLATIONS="${WITH_ABLATIONS:-0}"
ABLATION_TRACK="${ABLATION_TRACK:-demol}"
ABLATION_DATASET="${ABLATION_DATASET:-pcq}"

AUTO_PREPARE_DATA="${AUTO_PREPARE_DATA:-1}"
WORKERS="${WORKERS:-16}"
RUN_SMOKE="${RUN_SMOKE:-1}"
STRICT_GOTEN="${STRICT_GOTEN:-0}"
FORCE_RERUN="${FORCE_RERUN:-0}"
QUICK_TEST="${QUICK_TEST:-0}"
DRY_RUN="${DRY_RUN:-0}"

# Optional comma-separated DFT Oracle MAEs for Conformational Tax Recovery %, e.g. "pcq=91.4,m3d=10.8"
ORACLE_MAE="${ORACLE_MAE:-}"

# Optional warm-start backbone checkpoints
DEMOL_BACKBONE_CKPT="${DEMOL_BACKBONE_CKPT:-}"
GOTEN_BACKBONE_CKPT="${GOTEN_BACKBONE_CKPT:-}"

# --- Distributed & training hyper-parameters ---
NPROC="${NPROC:-1}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29573}"
DEVICE="${DEVICE:-cuda}"
AMP="${AMP:-bf16}"
SEED="${SEED:-42}"

BATCH_SIZE="${BATCH_SIZE:-32}"
ACCUM_STEPS="${ACCUM_STEPS:-}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1024}"
NUM_WORKERS="${NUM_WORKERS:-4}"

STEPS_PCQ="${STEPS_PCQ:-100000}"
STEPS_M3D="${STEPS_M3D:-100000}"
STEPS_QM9="${STEPS_QM9:-40000}"

# Concurrent R=0 || R=3 single-node split-GPU knobs
CONCURRENT_BASELINE="${CONCURRENT_BASELINE:-0}"
DEVICES_R0="${DEVICES_R0:-}"
DEVICES_R3="${DEVICES_R3:-}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"

mkdir -p "${EXP_ROOT}"

csv_contains() {
  local csv=",$1,"
  local needle="$2"
  [[ "${csv}" == *",${needle},"* ]]
}

check_goten_available() {
  "${PYTHON_BIN}" -c "import sys; sys.path.insert(0, '${REPO_ROOT}/src'); from chemfix.models import vendor_goten_available; raise SystemExit(0 if vendor_goten_available() else 1)" >/dev/null 2>&1
}

GOTEN_READY=1
if ! check_goten_available; then
  GOTEN_READY=0
  if csv_contains "${TRACKS}" "goten"; then
    if [[ "${STRICT_GOTEN}" == "1" ]]; then
      echo "[ERROR] Track B (goten) dependencies (torch_geometric / e3nn) are missing and STRICT_GOTEN=1." >&2
      echo "        Install with: pip install -e '.[goten]'" >&2
      exit 1
    else
      echo "[WARN] Track B (goten) dependencies (torch_geometric / e3nn) not installed; skipping goten arms."
      echo "       (Install via 'pip install -e \".[goten]\"' or set STRICT_GOTEN=1 to enforce.)"
    fi
  fi
fi

# --- Filter active (track, dataset) pairs ---
ACTIVE_PAIRS=()
REQ_DATASETS=()
ACTIVE_TRACKS=()

add_unique() {
  local arr_name="$1"
  local val="$2"
  eval "local cur=(\"\${${arr_name}[@]+\"\${${arr_name}[@]}\"}\")"
  local item
  for item in ${cur[@]+"${cur[@]}"}; do
    [[ "${item}" == "${val}" ]] && return 0
  done
  eval "${arr_name}+=(\"${val}\")"
}

IFS=',' read -r -a RAW_PAIRS <<< "${MATRIX_PAIRS}"
for raw_pair in "${RAW_PAIRS[@]}"; do
  pair="$(echo "${raw_pair}" | tr -d '[:space:]')"
  [[ -z "${pair}" ]] && continue
  tr="${pair%%:*}"
  ds="${pair##*:}"
  if ! csv_contains "${TRACKS}" "${tr}"; then
    continue
  fi
  if ! csv_contains "${DATASETS}" "${ds}"; then
    continue
  fi
  if [[ "${tr}" == "goten" && "${GOTEN_READY}" != "1" ]]; then
    continue
  fi
  ACTIVE_PAIRS+=( "${tr}:${ds}" )
  add_unique REQ_DATASETS "${ds}"
  add_unique ACTIVE_TRACKS "${tr}"
done

if [[ "${WITH_ABLATIONS}" == "1" ]]; then
  if [[ "${ABLATION_TRACK}" != "goten" || "${GOTEN_READY}" == "1" ]]; then
    if csv_contains "${TRACKS}" "${ABLATION_TRACK}" && csv_contains "${DATASETS}" "${ABLATION_DATASET}"; then
      add_unique REQ_DATASETS "${ABLATION_DATASET}"
      add_unique ACTIVE_TRACKS "${ABLATION_TRACK}"
    fi
  fi
fi

if (( ${#ACTIVE_PAIRS[@]} == 0 )) && [[ "${WITH_ABLATIONS}" != "1" ]]; then
  echo "[ERROR] No active experiment arms selected (TRACKS=${TRACKS}, DATASETS=${DATASETS})." >&2
  exit 1
fi

# --- Step 1: Data Preparation (or Synthetic Quick-Test Cache) ---
QUICK_CACHE_DIR="${EXP_ROOT}/_quick_test_data/cache"
QUICK_PLANS_DIR="${EXP_ROOT}/_quick_test_data/plans"

if [[ "${QUICK_TEST}" == "1" ]]; then
  if [[ "${NODE_RANK}" == "0" && ! -f "${QUICK_CACHE_DIR}/index.npy" ]]; then
    echo "== [quick-test] Generating synthetic conformation-refinement cache & plans =="
    "${PYTHON_BIN}" -c "
import sys
sys.path.insert(0, '${REPO_ROOT}/src')
from chemfix.cli.main import _write_synthetic_smoke_cache
_write_synthetic_smoke_cache('${QUICK_CACHE_DIR}', '${QUICK_PLANS_DIR}', n_mols=24)
"
  fi
  # Auto-fallback to CPU if CUDA is unavailable in quick-test mode
  if [[ "${DEVICE}" == "cuda" ]]; then
    if ! "${PYTHON_BIN}" -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
      DEVICE="cpu"
    fi
  fi
  AMP="none"
elif [[ "${DRY_RUN}" != "1" ]]; then
  MISSING_DS=()
  for ds in ${REQ_DATASETS[@]+"${REQ_DATASETS[@]}"}; do
    if [[ ! -f "${DATA_ROOT}/${ds}_pairs_cache/index.npy" || ! -f "${DATA_ROOT}/${ds}_pairs_plans/quad_atoms.npy" ]]; then
      MISSING_DS+=( "${ds}" )
    fi
  done
  if (( ${#MISSING_DS[@]} > 0 )); then
    missing_csv="$(IFS=','; echo "${MISSING_DS[*]}")"
    if [[ "${AUTO_PREPARE_DATA}" == "1" && "${NODE_RANK}" == "0" ]]; then
      echo "== [data] Auto-preparing missing datasets: ${missing_csv} =="
      DATA_ROOT="${DATA_ROOT}" DATASETS="${missing_csv}" WORKERS="${WORKERS}" \
        PYTHON_BIN="${PYTHON_BIN}" bash "${REPO_ROOT}/scripts/prepare_all_data.sh"
    else
      echo "[ERROR] Missing converted caches for: ${missing_csv} under ${DATA_ROOT}/." >&2
      echo "        Run: bash scripts/prepare_all_data.sh (or set AUTO_PREPARE_DATA=1 on rank 0)." >&2
      exit 1
    fi
  fi
fi

# --- Helper: Refresh Main Table Report (Rank 0 only) ---
refresh_main_table() {
  if [[ "${NODE_RANK}" != "0" || "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  local oracle_flags=()
  if [[ -n "${ORACLE_MAE}" ]]; then
    IFS=',' read -r -a raw_oracles <<< "${ORACLE_MAE}"
    local item
    for item in "${raw_oracles[@]}"; do
      item="$(echo "${item}" | tr -d '[:space:]')"
      [[ -n "${item}" ]] && oracle_flags+=( --oracle-mae "${item}" )
    done
  fi
  echo ""
  echo "======================================================================"
  echo "== [summarize] Updating Main Table under ${EXP_ROOT} =="
  echo "======================================================================"
  "${PYTHON_BIN}" -m chemfix summarize \
    --exp-root "${EXP_ROOT}" \
    ${oracle_flags[@]+"${oracle_flags[@]}"}
}

# --- Step 2: Pre-Flight Closed-Loop Smoke Gate ---
run_launcher() {
  local nproc_local="$1"
  local port_local="$2"
  shift 2
  if (( nproc_local > 1 || NNODES > 1 )); then
    "${TORCHRUN_BIN}" \
      --nnodes="${NNODES}" \
      --node_rank="${NODE_RANK}" \
      --nproc_per_node="${nproc_local}" \
      --rdzv_backend=c10d \
      --rdzv_endpoint="${MASTER_ADDR}:${port_local}" \
      -m chemfix "$@"
  else
    "${PYTHON_BIN}" -m chemfix "$@"
  fi
}

if [[ "${RUN_SMOKE}" == "1" && "${DRY_RUN}" != "1" ]]; then
  for tr in ${ACTIVE_TRACKS[@]+"${ACTIVE_TRACKS[@]}"}; do
    echo "== [smoke] Pre-flight verification for track=${tr} (nproc=${NPROC}, nnodes=${NNODES}) =="
    run_launcher "${NPROC}" "${MASTER_PORT}" \
      smoke --track "${tr}" --preset smoke --steps 2 --batch-size 4 --accum-steps 1 \
      --amp "${AMP}" --device "${DEVICE}"
  done
fi

# --- Step 3: Arm Execution Engine ---
dataset_paths_and_steps() {
  local ds="$1"
  if [[ "${QUICK_TEST}" == "1" ]]; then
    ARM_CACHE="${QUICK_CACHE_DIR}"
    ARM_PLANS="${QUICK_PLANS_DIR}"
    ARM_STEPS=4
    ARM_WARMUP=1
    ARM_EVAL_EVERY=2
    ARM_SAVE_EVERY=4
    ARM_LOG_EVERY=1
    ARM_BATCH=4
    ARM_WORKERS=0
  else
    ARM_CACHE="${DATA_ROOT}/${ds}_pairs_cache"
    ARM_PLANS="${DATA_ROOT}/${ds}_pairs_plans"
    case "${ds}" in
      pcq) ARM_STEPS="${STEPS_PCQ}" ;;
      m3d) ARM_STEPS="${STEPS_M3D}" ;;
      qm9) ARM_STEPS="${STEPS_QM9}" ;;
      *)   ARM_STEPS="${STEPS_PCQ}" ;;
    esac
    ARM_WARMUP=$(( ARM_STEPS < 4000 ? (ARM_STEPS / 10 + 1) : 2000 ))
    ARM_EVAL_EVERY=1000
    ARM_SAVE_EVERY=5000
    ARM_LOG_EVERY=100
    ARM_BATCH="${BATCH_SIZE}"
    ARM_WORKERS="${NUM_WORKERS}"
  fi
}

compute_accum_steps() {
  local nproc_local="$1"
  local batch_local="$2"
  if [[ "${QUICK_TEST}" == "1" ]]; then
    echo 1
    return 0
  fi
  if [[ -n "${ACCUM_STEPS}" ]]; then
    echo "${ACCUM_STEPS}"
    return 0
  fi
  local world=$(( NNODES * nproc_local ))
  local denom=$(( batch_local * world ))
  local accum=$(( (GLOBAL_BATCH_SIZE + denom / 2) / denom ))
  (( accum < 1 )) && accum=1
  echo "${accum}"
}

run_single_arm() {
  local arm_id="$1"
  local track="$2"
  local ds="$3"
  local role="$4"
  local nproc_local="$5"
  local port_local="$6"
  shift 6
  local extra_overrides=( "$@" )

  local out_dir="${EXP_ROOT}/${arm_id}"
  if [[ "${FORCE_RERUN}" != "1" && -f "${out_dir}/final_metrics.json" ]]; then
    echo "== [SKIP] ${arm_id}: already completed (${out_dir}/final_metrics.json) =="
    return 0
  fi

  dataset_paths_and_steps "${ds}"
  local accum_local
  accum_local="$(compute_accum_steps "${nproc_local}" "${ARM_BATCH}")"
  local eff_global=$(( ARM_BATCH * accum_local * NNODES * nproc_local ))

  local cfg_args=()
  if [[ "${QUICK_TEST}" == "1" ]]; then
    cfg_args+=( --preset smoke )
  else
    if [[ "${track}" == "demol" ]]; then
      cfg_args+=( --config "${REPO_ROOT}/configs/demol_12L_d768.json" )
    else
      cfg_args+=( --config "${REPO_ROOT}/configs/goten_base.json" )
    fi
  fi

  if [[ "${track}" == "demol" && -n "${DEMOL_BACKBONE_CKPT}" ]]; then
    cfg_args+=( --backbone-ckpt "${DEMOL_BACKBONE_CKPT}" )
  elif [[ "${track}" == "goten" && -n "${GOTEN_BACKBONE_CKPT}" ]]; then
    cfg_args+=( --backbone-ckpt "${GOTEN_BACKBONE_CKPT}" )
  fi

  if [[ "${FORCE_RERUN}" != "1" && -f "${out_dir}/last.pt" ]]; then
    echo "== [RESUME] ${arm_id}: resuming from ${out_dir}/last.pt =="
    cfg_args+=( --resume "${out_dir}/last.pt" )
  fi

  if [[ "${DRY_RUN}" == "1" ]]; then
    cfg_args+=( --dry-run )
  fi

  echo ""
  echo "----------------------------------------------------------------------"
  echo "== [RUN] ${arm_id} (role=${role}, track=${track}, dataset=${ds}, steps=${ARM_STEPS}, nproc=${nproc_local}, accum=${accum_local}, global_batch=${eff_global}) =="
  echo "----------------------------------------------------------------------"

  run_launcher "${nproc_local}" "${port_local}" \
    train \
    --track "${track}" \
    ${cfg_args[@]+"${cfg_args[@]}"} \
    --cache "${ARM_CACHE}" \
    --plans "${ARM_PLANS}" \
    --out-dir "${out_dir}" \
    --device "${DEVICE}" \
    --set-train "seed=${SEED}" \
    --set-train "total_steps=${ARM_STEPS}" \
    --set-train "warmup_steps=${ARM_WARMUP}" \
    --set-train "batch_size=${ARM_BATCH}" \
    --set-train "accum_steps=${accum_local}" \
    --set-train "num_workers=${ARM_WORKERS}" \
    --set-train "amp=${AMP}" \
    --set-train "log_every=${ARM_LOG_EVERY}" \
    --set-train "eval_every=${ARM_EVAL_EVERY}" \
    --set-train "save_every=${ARM_SAVE_EVERY}" \
    ${extra_overrides[@]+"${extra_overrides[@]}"}
}

count_csv_items() {
  local csv="$1"
  if [[ -z "${csv}" ]]; then
    echo 0
    return 0
  fi
  IFS=',' read -r -a items <<< "${csv}"
  echo "${#items[@]}"
}

auto_split_devices() {
  if [[ -n "${DEVICES_R0}" && -n "${DEVICES_R3}" ]]; then
    return 0
  fi
  if (( NPROC < 2 )); then
    echo "[ERROR] CONCURRENT_BASELINE=1 requires NPROC>=2 or explicit DEVICES_R0 & DEVICES_R3." >&2
    exit 1
  fi
  local n_r0=$(( NPROC / 4 ))
  (( n_r0 < 1 )) && n_r0=1
  local r0_list=()
  local r3_list=()
  local i
  for (( i = 0; i < NPROC; i++ )); do
    if (( i < n_r0 )); then
      r0_list+=( "${i}" )
    else
      r3_list+=( "${i}" )
    fi
  done
  DEVICES_R0="$(IFS=','; echo "${r0_list[*]}")"
  DEVICES_R3="$(IFS=','; echo "${r3_list[*]}")"
}

# --- Step 4: Run Table 1 Main Experiment Matrix ---
for pair in ${ACTIVE_PAIRS[@]+"${ACTIVE_PAIRS[@]}"}; do
  tr="${pair%%:*}"
  ds="${pair##*:}"
  base_id="E0_${tr}_${ds}"
  if [[ "${tr}" == "demol" ]]; then
    main_id="E1_${tr}_${ds}"
  else
    main_id="E3_${tr}_${ds}"
  fi

  if [[ "${CONCURRENT_BASELINE}" == "1" ]]; then
    if (( NNODES > 1 )); then
      echo "[ERROR] CONCURRENT_BASELINE=1 split-GPU mode is for single-node runs (NNODES=1)." >&2
      echo "        For multi-node concurrent runs, launch two jobs pointing to the same EXP_ROOT." >&2
      exit 1
    fi
    auto_split_devices
    nproc_r0="$(count_csv_items "${DEVICES_R0}")"
    nproc_r3="$(count_csv_items "${DEVICES_R3}")"
    port_r0="${MASTER_PORT}"
    port_r3=$(( MASTER_PORT + 1 ))

    echo "== [CONCURRENT] Launching ${base_id} (GPUs=${DEVICES_R0}) || ${main_id} (GPUs=${DEVICES_R3}) =="
    (
      export CUDA_VISIBLE_DEVICES="${DEVICES_R0}"
      run_single_arm "${base_id}" "${tr}" "${ds}" "baseline" "${nproc_r0}" "${port_r0}" \
        --set-refine "n_rounds=0"
    ) &
    pid_r0=$!

    (
      export CUDA_VISIBLE_DEVICES="${DEVICES_R3}"
      run_single_arm "${main_id}" "${tr}" "${ds}" "main" "${nproc_r3}" "${port_r3}" \
        --set-refine "n_rounds=3" --set-refine "head_type=basin"
    ) &
    pid_r3=$!

    rc_r0=0
    rc_r3=0
    wait "${pid_r0}" || rc_r0=$?
    wait "${pid_r3}" || rc_r3=$?
    if (( rc_r0 != 0 || rc_r3 != 0 )); then
      echo "[ERROR] Concurrent pair failed (${base_id} rc=${rc_r0}, ${main_id} rc=${rc_r3})." >&2
      refresh_main_table || true
      exit 1
    fi
    refresh_main_table
  else
    run_single_arm "${base_id}" "${tr}" "${ds}" "baseline" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=0"
    refresh_main_table

    run_single_arm "${main_id}" "${tr}" "${ds}" "main" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "head_type=basin"
    refresh_main_table
  fi
done

# --- Step 5: Optional Table 2 Mechanism Ablations ---
if [[ "${WITH_ABLATIONS}" == "1" ]]; then
  tr="${ABLATION_TRACK}"
  ds="${ABLATION_DATASET}"
  if [[ "${tr}" == "goten" && "${GOTEN_READY}" != "1" ]]; then
    echo "[WARN] Skipping ablations on goten because Track B dependencies are not installed."
  elif csv_contains "${TRACKS}" "${tr}" && csv_contains "${DATASETS}" "${ds}"; then
    # Ensure R=0 baseline and R=3 main reference exist for the ablation (track, dataset)
    base_id="E0_${tr}_${ds}"
    main_id="$( [[ "${tr}" == "demol" ]] && echo "E1_${tr}_${ds}" || echo "E3_${tr}_${ds}" )"
    run_single_arm "${base_id}" "${tr}" "${ds}" "baseline" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=0"
    run_single_arm "${main_id}" "${tr}" "${ds}" "main" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "head_type=basin"

    # E2a: Continuous regression head vs Basin attractor dual-head
    run_single_arm "E2a_${tr}_${ds}_cont" "${tr}" "${ds}" "ablation" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "head_type=cont"
    refresh_main_table

    # E2b: Refinement round count ablations (R=1, R=5)
    run_single_arm "E2b_${tr}_${ds}_r1" "${tr}" "${ds}" "ablation" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=1" --set-refine "head_type=basin"
    refresh_main_table

    run_single_arm "E2b_${tr}_${ds}_r5" "${tr}" "${ds}" "ablation" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=5" --set-refine "head_type=basin"
    refresh_main_table

    # E2c: Remove non-bonded steric clash hinge regularization
    run_single_arm "E2c_${tr}_${ds}_noclash" "${tr}" "${ds}" "ablation" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-loss "w_clash=0.0"
    refresh_main_table

    # E2d: Detach inter-round gradient (open-loop vs closed-loop property gradient)
    run_single_arm "E2d_${tr}_${ds}_detach" "${tr}" "${ds}" "ablation" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "detach_inter_rounds=true"
    refresh_main_table

    if [[ "${tr}" == "demol" ]]; then
      # E2e: Single-channel cos torsion bias (chiral-blind ablation)
      run_single_arm "E2e_${tr}_${ds}_single_tors" "${tr}" "${ds}" "ablation" "${NPROC}" "${MASTER_PORT}" \
        --set-refine "n_rounds=3" --set-model "tors_dual_channel=false"
      refresh_main_table

      # E2f: Remove explicit bond-level internal-coordinate feature injection
      run_single_arm "E2f_${tr}_${ds}_no_ic" "${tr}" "${ds}" "ablation" "${NPROC}" "${MASTER_PORT}" \
        --set-refine "n_rounds=3" --set-model "bond_ic_feats=false"
      refresh_main_table
    fi
  fi
fi

# --- Step 6: Final Table Summary ---
refresh_main_table

if [[ "${NODE_RANK}" == "0" && "${DRY_RUN}" != "1" ]]; then
  echo ""
  echo "== [DONE] Full Main Table artifacts ready: =="
  echo "   Markdown : ${EXP_ROOT}/main_table.md"
  echo "   CSV      : ${EXP_ROOT}/main_table.csv"
  echo "   JSON     : ${EXP_ROOT}/main_table.json"
fi
