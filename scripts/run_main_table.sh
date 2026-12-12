#!/usr/bin/env bash
# Focused Core Experiment Pipeline & Automated Table Generator (DeMol ICLR 2026 / GotenNet ICLR 2025 Layout).
#
# Operates directly on preprocessed paired conformations (`pcq_pairs`, `m3d_pairs`, `qm9_pairs`):
#   1. Auto-prepares/validates paired datasets with official paper splits:
#        - PCQM4Mv2   : 3,305,349 train / 73,257 paired val (or external OGB 73,545 valid)
#        - Molecule3D : 3,899,647 total, official 6:2:2 Random + 6:2:2 Bemis-Murcko Scaffold OOD
#        - QM9        : GotenNet/TorchMD-NET official 110k / 10k / 10,831 (seed=1, key-aligned)
#   2. Runs pre-flight closed-loop smoke self-tests (single-GPU or torchrun DDP)
#   3. Executes Table 1 — Main Benchmark Comparison (10 trainings + 5 zero-cost K=4 ensemble evals):
#        Across `demol:pcq`, `goten:m3d`, `goten:m3d_scaffold`, `goten:qm9`, `demol:qm9`:
#        - E0_vanilla_* : Original unmodified DeMol / GotenNet paper baseline (R=0)
#        - E0ens4_*     : Equal-compute K=4 conformer ensemble on E0_vanilla best.pt (0 train steps)
#        - E1_* / E3_*  : DeMol / GotenNet + ChemFix (R=3 closed-loop basin surgery, Ours)
#   4. Executes Table 2 — Core Component Ablation Study (8 trainings at locked 100k budget):
#        On `demol:pcq` (WITH_ABLATIONS=1 or FULL_SUITE=1), organized into Reference + 3 Mandatory Themes:
#        - Reference Anchors (2): Vanilla DeMol (R=0) vs DeMol + ChemFix Full (R=3)
#        - Theme 1 — Head & Surgery Paradigm (2): Continuous Torsion Head vs Free 3D Cartesian Head
#        - Theme 2 — Soft-Plane Geometric Coverage (2): ① Conj-Only (11.5%) vs ①+②+③ Acyclic-Only (w/o ④ Ring)
#        - Theme 3 — End-to-End Closed-Loop Coupling (2): Static Chiral IC Only (R=0) vs Two-Stage Open-Loop
#   5. Executes Table 3 — Hyperparameter Analysis on Refinement Rounds R in {0,1,2,3,4} (3 new trainings):
#        Reuses R=0 and R=3 from Table 2 + trains R=1, R=2, R=4 (WITH_HYPERPARAM=1 or FULL_SUITE=1).
#   6. Renders publication-ready Markdown / CSV / JSON tables & manifest under <EXP_ROOT>/.
#
# Common usage examples:
#   # 0) Preview the 26-item Core Experiment Checklist (21 trainings + 5 zero-cost evals, read-only):
#   LIST_ONLY=1 FULL_SUITE=1 bash scripts/run_main_table.sh
#
#   # 1) Launch the complete 3-Table Paper Suite (Table 1 Main + Table 2 Ablations + Table 3 Hyperparam R):
#   NPROC=8 FULL_SUITE=1 bash scripts/run_main_table.sh
#
#   # 2) Launch Table 1 Main Benchmarks only (10 trainings + 5 zero-cost evals):
#   NPROC=8 bash scripts/run_main_table.sh
#
#   # 3) Concurrent split-GPU mode (2 GPUs R=0 baseline || 6 GPUs R=3 ChemFix, locked global batch 1024):
#   CONCURRENT_BASELINE=1 DEVICES_R0="0,1" DEVICES_R3="2,3,4,5,6,7" GLOBAL_BATCH_SIZE=1024 \
#     FULL_SUITE=1 bash scripts/run_main_table.sh
#
#   # 4) Synthetic end-to-end verification of Table 1 + Table 2 (no external data needed):
#   QUICK_TEST=1 FULL_SUITE=1 bash scripts/run_main_table.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

# --- Suite & directory options ---
EXP_ROOT="${EXP_ROOT:-outputs/main_table_suite}"
DATA_ROOT="${DATA_ROOT:-data}"
MATRIX_PAIRS="${MATRIX_PAIRS:-demol:pcq,goten:m3d,goten:m3d_scaffold,goten:qm9,demol:qm9}"
TRACKS="${TRACKS:-demol,goten}"
DATASETS="${DATASETS:-pcq,m3d,m3d_scaffold,qm9}"

FULL_SUITE="${FULL_SUITE:-0}"
LIST_ONLY="${LIST_ONLY:-0}"

WITH_VANILLA_PAPER_BASELINE="${WITH_VANILLA_PAPER_BASELINE:-1}"
WITH_IC_R0_IN_MAIN="${WITH_IC_R0_IN_MAIN:-0}"
WITH_ORACLE="${WITH_ORACLE:-0}"
WITH_ENSEMBLE_BASELINE="${WITH_ENSEMBLE_BASELINE:-1}"
ENSEMBLE_K="${ENSEMBLE_K:-4}"

# Budget profiles: "paper" (DeMol 1.5M/150k PCQ, GotenNet 300k M3D & 500k QM9) or "stage_a" (100k fast gate)
BUDGET_PROFILE="${BUDGET_PROFILE:-paper}"
ABLATION_BUDGET_PROFILE="${ABLATION_BUDGET_PROFILE:-stage_a}"

QM9_ALL_TARGETS="${QM9_ALL_TARGETS:-0}"
if [[ "${QM9_ALL_TARGETS}" == "1" ]]; then
  QM9_TARGETS="${QM9_TARGETS:-mu,alpha,homo,lumo,gap,r2,zpve,u0,u298,h298,g298,cv}"
else
  QM9_TARGETS="${QM9_TARGETS:-gap}"
fi

if [[ "${FULL_SUITE}" == "1" ]]; then
  WITH_ABLATIONS="${WITH_ABLATIONS:-1}"
  WITH_HYPERPARAM="${WITH_HYPERPARAM:-1}"
else
  WITH_ABLATIONS="${WITH_ABLATIONS:-0}"
  WITH_HYPERPARAM="${WITH_HYPERPARAM:-0}"
fi
ABLATION_TRACK="${ABLATION_TRACK:-demol}"
ABLATION_DATASET="${ABLATION_DATASET:-pcq}"

AUTO_PREPARE_DATA="${AUTO_PREPARE_DATA:-1}"
WORKERS="${WORKERS:-16}"
RUN_SMOKE="${RUN_SMOKE:-1}"
STRICT_GOTEN="${STRICT_GOTEN:-0}"
FORCE_RERUN="${FORCE_RERUN:-0}"
QUICK_TEST="${QUICK_TEST:-0}"
DRY_RUN="${DRY_RUN:-0}"

# Paper-exact model configs
DEMOL_CONFIG="${DEMOL_CONFIG:-${REPO_ROOT}/configs/demol_paper_180m.json}"
DEMOL_PAPER_PCQ_CONFIG="${DEMOL_PAPER_PCQ_CONFIG:-${REPO_ROOT}/configs/demol_paper_pcq_1p5m.json}"
GOTEN_CONFIG="${GOTEN_CONFIG:-${REPO_ROOT}/configs/goten_large.json}"
GOTEN_PAPER_M3D_CONFIG="${GOTEN_PAPER_M3D_CONFIG:-${REPO_ROOT}/configs/goten_paper_m3d.json}"
GOTEN_PAPER_QM9_CONFIG="${GOTEN_PAPER_QM9_CONFIG:-${REPO_ROOT}/configs/goten_paper_qm9.json}"

ORACLE_MAE="${ORACLE_MAE:-}"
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
SEEDS="${SEEDS:-${SEED}}"

BATCH_SIZE="${BATCH_SIZE:-32}"
ACCUM_STEPS="${ACCUM_STEPS:-}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1024}"
NUM_WORKERS="${NUM_WORKERS:-4}"

STEPS_PCQ="${STEPS_PCQ:-}"
STEPS_M3D="${STEPS_M3D:-}"
STEPS_QM9="${STEPS_QM9:-}"

CONCURRENT_BASELINE="${CONCURRENT_BASELINE:-0}"
DEVICES_R0="${DEVICES_R0:-}"
DEVICES_R3="${DEVICES_R3:-}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"

render_manifest() {
  if [[ "${NODE_RANK}" != "0" ]]; then
    return 0
  fi
  local write_files="${1:-1}"
  local man_flags=(
    --budget-profile "${BUDGET_PROFILE}"
    --ablation-budget-profile "${ABLATION_BUDGET_PROFILE}"
    --seeds "${SEEDS}"
  )
  if [[ -d "${EXP_ROOT}" ]]; then
    man_flags+=( --exp-root "${EXP_ROOT}" )
  fi
  if [[ "${write_files}" == "1" ]]; then
    mkdir -p "${EXP_ROOT}"
    man_flags+=(
      --out-md "${EXP_ROOT}/experiment_manifest.md"
      --out-json "${EXP_ROOT}/experiment_manifest.json"
    )
  fi
  [[ "${WITH_ORACLE}" == "1" ]] && man_flags+=( --with-oracle )
  [[ "${WITH_IC_R0_IN_MAIN}" == "1" ]] && man_flags+=( --with-ic-r0-in-main )
  [[ "${WITH_VANILLA_PAPER_BASELINE}" != "1" ]] && man_flags+=( --no-vanilla )
  [[ "${WITH_ENSEMBLE_BASELINE}" != "1" ]] && man_flags+=( --no-ensemble )
  [[ "${WITH_ABLATIONS}" != "1" ]] && man_flags+=( --no-ablations )
  [[ "${WITH_HYPERPARAM}" != "1" ]] && man_flags+=( --no-hyperparam )
  [[ "${QM9_TARGETS}" != "gap" ]] && man_flags+=( --qm9-all-targets )
  "${PYTHON_BIN}" -m chemfix manifest "${man_flags[@]}"
}

if [[ "${LIST_ONLY}" == "1" ]]; then
  render_manifest "${WRITE_MANIFEST:-0}"
  exit 0
fi

mkdir -p "${EXP_ROOT}"

csv_contains() {
  local csv=",$1,"
  local needle="$2"
  [[ "${csv}" == *",${needle},"* ]]
}

base_dataset_of() {
  local ds="$1"
  case "${ds}" in
    m3d_scaffold) echo "m3d" ;;
    *)            echo "${ds}" ;;
  esac
}

split_variant_of() {
  local ds="$1"
  case "${ds}" in
    m3d_scaffold) echo "scaffold" ;;
    *)            echo "default" ;;
  esac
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
  if ! csv_contains "${TRACKS}" "${tr}" || ! csv_contains "${DATASETS}" "${ds}"; then
    continue
  fi
  if [[ "${tr}" == "goten" && "${GOTEN_READY}" != "1" ]]; then
    continue
  fi
  ACTIVE_PAIRS+=( "${tr}:${ds}" )
  add_unique REQ_DATASETS "$(base_dataset_of "${ds}")"
  add_unique ACTIVE_TRACKS "${tr}"
done

if [[ "${WITH_ABLATIONS}" == "1" || "${WITH_HYPERPARAM}" == "1" ]]; then
  if [[ "${ABLATION_TRACK}" != "goten" || "${GOTEN_READY}" == "1" ]]; then
    if csv_contains "${TRACKS}" "${ABLATION_TRACK}" && csv_contains "${DATASETS}" "${ABLATION_DATASET}"; then
      add_unique REQ_DATASETS "$(base_dataset_of "${ABLATION_DATASET}")"
      add_unique ACTIVE_TRACKS "${ABLATION_TRACK}"
    fi
  fi
fi

if (( ${#ACTIVE_PAIRS[@]} == 0 )) && [[ "${WITH_ABLATIONS}" != "1" ]] && [[ "${WITH_HYPERPARAM}" != "1" ]]; then
  echo "[ERROR] No active experiment arms selected (TRACKS=${TRACKS}, DATASETS=${DATASETS})." >&2
  exit 1
fi

# --- Step 1: Data Preparation (or Multi-Scaffold 4-Plane Synthetic Quick-Test Cache) ---
QUICK_CACHE_DIR="${EXP_ROOT}/_quick_test_data/cache"
QUICK_PLANS_DIR="${EXP_ROOT}/_quick_test_data/plans"

if [[ "${QUICK_TEST}" == "1" ]]; then
  if [[ "${NODE_RANK}" == "0" && ! -f "${QUICK_CACHE_DIR}/index.npy" ]]; then
    echo "== [quick-test] Generating multi-scaffold 4-plane-type synthetic cache & plans =="
    "${PYTHON_BIN}" -c "
import sys
sys.path.insert(0, '${REPO_ROOT}/src')
from chemfix.cli.main import _write_synthetic_smoke_cache
_write_synthetic_smoke_cache('${QUICK_CACHE_DIR}', '${QUICK_PLANS_DIR}', n_mols=30)
"
  fi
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
    elif [[ "${ds}" == "m3d" && ! -f "${DATA_ROOT}/m3d_pairs_cache/split_scaffold.npy" ]]; then
      MISSING_DS+=( "${ds}" )
    fi
  done
  if (( ${#MISSING_DS[@]} > 0 )); then
    missing_csv="$(IFS=','; echo "${MISSING_DS[*]}")"
    if [[ "${AUTO_PREPARE_DATA}" == "1" && "${NODE_RANK}" == "0" ]]; then
      echo "== [data] Auto-preparing missing paired datasets: ${missing_csv} =="
      DATA_ROOT="${DATA_ROOT}" DATASETS="${missing_csv}" WORKERS="${WORKERS}" \
        PYTHON_BIN="${PYTHON_BIN}" bash "${REPO_ROOT}/scripts/prepare_all_data.sh"
    else
      echo "[ERROR] Missing converted caches for: ${missing_csv} under ${DATA_ROOT}/." >&2
      echo "        Run: bash scripts/prepare_all_data.sh" >&2
      exit 1
    fi
  fi
fi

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
  echo "== [summarize] Updating Experiment Suite Report under ${EXP_ROOT} =="
  echo "======================================================================"
  "${PYTHON_BIN}" -m chemfix summarize \
    --exp-root "${EXP_ROOT}" \
    ${oracle_flags[@]+"${oracle_flags[@]}"}
  render_manifest 1 >/dev/null
}

render_manifest 1 >/dev/null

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
IFS=',' read -r -a SEED_LIST <<< "${SEEDS}"
MULTI_SEED=0
(( ${#SEED_LIST[@]} > 1 )) && MULTI_SEED=1

format_arm_id() {
  local base_name="$1"
  local cur_seed="$2"
  if (( MULTI_SEED == 1 )); then
    echo "${base_name}_s${cur_seed}"
  else
    echo "${base_name}"
  fi
}

dataset_paths_and_steps() {
  local ds="$1"
  local track_hint="${2:-demol}"
  local profile_override="${3:-${BUDGET_PROFILE}}"
  local base_ds
  base_ds="$(base_dataset_of "${ds}")"
  ARM_SPLIT_VARIANT="$(split_variant_of "${ds}")"
  ARM_AMP="${AMP}"
  ARM_GLOBAL_BATCH="${GLOBAL_BATCH_SIZE}"
  ARM_CONFIG=""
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
    ARM_GLOBAL_BATCH=4
  else
    ARM_CACHE="${DATA_ROOT}/${base_ds}_pairs_cache"
    ARM_PLANS="${DATA_ROOT}/${base_ds}_pairs_plans"
    if [[ "${profile_override}" == "paper" ]]; then
      case "${base_ds}" in
        pcq)
          ARM_STEPS="${STEPS_PCQ:-1500000}"
          ARM_WARMUP=150000
          ARM_EVAL_EVERY=5000
          ARM_SAVE_EVERY=25000
          ARM_CONFIG="${DEMOL_PAPER_PCQ_CONFIG}"
          ;;
        m3d)
          ARM_STEPS="${STEPS_M3D:-300000}"
          ARM_WARMUP=10000
          ARM_EVAL_EVERY=2500
          ARM_SAVE_EVERY=10000
          ARM_CONFIG="${GOTEN_PAPER_M3D_CONFIG}"
          ;;
        qm9)
          if [[ "${track_hint}" == "goten" ]]; then
            ARM_STEPS="${STEPS_QM9:-500000}"
            ARM_WARMUP=10000
            ARM_EVAL_EVERY=3437
            ARM_SAVE_EVERY=10000
            ARM_GLOBAL_BATCH=32
            ARM_AMP="none"
            ARM_CONFIG="${GOTEN_PAPER_QM9_CONFIG}"
          else
            ARM_STEPS="${STEPS_QM9:-100000}"
            ARM_WARMUP=10000
            ARM_EVAL_EVERY=1000
            ARM_SAVE_EVERY=5000
            ARM_CONFIG="${DEMOL_CONFIG}"
          fi
          ;;
        *)
          ARM_STEPS="${STEPS_PCQ:-1500000}"
          ARM_WARMUP=150000
          ARM_EVAL_EVERY=5000
          ARM_SAVE_EVERY=25000
          ;;
      esac
    else
      case "${base_ds}" in
        pcq) ARM_STEPS="${STEPS_PCQ:-100000}" ;;
        m3d) ARM_STEPS="${STEPS_M3D:-100000}" ;;
        qm9) ARM_STEPS="${STEPS_QM9:-40000}" ;;
        *)   ARM_STEPS="${STEPS_PCQ:-100000}" ;;
      esac
      ARM_WARMUP=$(( ARM_STEPS < 20000 ? (ARM_STEPS / 10 + 1) : 10000 ))
      ARM_EVAL_EVERY=1000
      ARM_SAVE_EVERY=5000
      if [[ "${track_hint}" == "goten" && "${base_ds}" == "m3d" ]]; then
        ARM_CONFIG="${GOTEN_PAPER_M3D_CONFIG}"
      elif [[ "${track_hint}" == "goten" && "${base_ds}" == "qm9" ]]; then
        ARM_CONFIG="${GOTEN_PAPER_QM9_CONFIG}"
      fi
    fi
    ARM_LOG_EVERY=100
    ARM_BATCH="${BATCH_SIZE}"
    ARM_WORKERS="${NUM_WORKERS}"
  fi
}

compute_accum_steps() {
  local nproc_local="$1"
  local batch_local="$2"
  local target_global="${3:-${GLOBAL_BATCH_SIZE}}"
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
  local accum=$(( (target_global + denom / 2) / denom ))
  (( accum < 1 )) && accum=1
  echo "${accum}"
}

run_single_arm() {
  local arm_id="$1"
  local track="$2"
  local ds="$3"
  local role="$4"
  local cur_seed="$5"
  local nproc_local="$6"
  local port_local="$7"
  shift 7
  local extra_overrides=( "$@" )

  local out_dir="${EXP_ROOT}/${arm_id}"
  if [[ "${FORCE_RERUN}" != "1" && -f "${out_dir}/final_metrics.json" ]]; then
    echo "== [SKIP] ${arm_id}: already completed (${out_dir}/final_metrics.json) =="
    return 0
  fi

  dataset_paths_and_steps "${ds}" "${track}" "${CURRENT_PROFILE:-${BUDGET_PROFILE}}"
  local accum_local
  accum_local="$(compute_accum_steps "${nproc_local}" "${ARM_BATCH}" "${ARM_GLOBAL_BATCH}")"
  local eff_global=$(( ARM_BATCH * accum_local * NNODES * nproc_local ))

  local cfg_args=()
  if [[ "${QUICK_TEST}" == "1" ]]; then
    cfg_args+=( --preset smoke )
  else
    if [[ -n "${ARM_CONFIG}" ]]; then
      cfg_args+=( --config "${ARM_CONFIG}" )
    elif [[ "${track}" == "demol" ]]; then
      cfg_args+=( --config "${DEMOL_CONFIG}" )
    else
      cfg_args+=( --config "${GOTEN_CONFIG}" )
    fi
  fi

  if [[ "${QUICK_TEST}" != "1" && "${ds}" == "pcq" && -f "${DATA_ROOT}/pcq_official_valid_cache/index.npy" ]]; then
    cfg_args+=(
      --val-cache "${DATA_ROOT}/pcq_official_valid_cache"
      --val-plans "${DATA_ROOT}/pcq_official_valid_plans"
    )
  fi

  # QM9 strictly trains from scratch (no pretrained backbone warm-start / fine-tuning on QM9)
  if [[ "${ds}" != "qm9" ]]; then
    if [[ "${track}" == "demol" && -n "${DEMOL_BACKBONE_CKPT}" ]]; then
      cfg_args+=( --backbone-ckpt "${DEMOL_BACKBONE_CKPT}" )
    elif [[ "${track}" == "goten" && -n "${GOTEN_BACKBONE_CKPT}" ]]; then
      cfg_args+=( --backbone-ckpt "${GOTEN_BACKBONE_CKPT}" )
    fi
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
  echo "== [RUN] ${arm_id} (role=${role}, track=${track}, dataset=${ds}, split=${ARM_SPLIT_VARIANT}, seed=${cur_seed}, steps=${ARM_STEPS}, nproc=${nproc_local}, accum=${accum_local}, global_batch=${eff_global}) =="
  echo "----------------------------------------------------------------------"

  run_launcher "${nproc_local}" "${port_local}" \
    train \
    --track "${track}" \
    ${cfg_args[@]+"${cfg_args[@]}"} \
    --cache "${ARM_CACHE}" \
    --plans "${ARM_PLANS}" \
    --out-dir "${out_dir}" \
    --device "${DEVICE}" \
    --split-variant "${ARM_SPLIT_VARIANT}" \
    --suite-role "${role}" \
    --suite-dataset "${ds}" \
    --set-train "seed=${cur_seed}" \
    --set-train "total_steps=${ARM_STEPS}" \
    --set-train "warmup_steps=${ARM_WARMUP}" \
    --set-train "batch_size=${ARM_BATCH}" \
    --set-train "accum_steps=${accum_local}" \
    --set-train "num_workers=${ARM_WORKERS}" \
    --set-train "amp=${ARM_AMP}" \
    --set-train "log_every=${ARM_LOG_EVERY}" \
    --set-train "eval_every=${ARM_EVAL_EVERY}" \
    --set-train "save_every=${ARM_SAVE_EVERY}" \
    ${extra_overrides[@]+"${extra_overrides[@]}"}
}

run_ensemble_eval_arm() {
  local ens_arm_id="$1"
  local src_arm_id="$2"
  local ds="$3"
  local cur_seed="$4"

  local ens_dir="${EXP_ROOT}/${ens_arm_id}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  if [[ "${FORCE_RERUN}" != "1" && -f "${ens_dir}/final_metrics.json" ]]; then
    echo "== [SKIP] ${ens_arm_id}: equal-compute K=${ENSEMBLE_K} ensemble already evaluated =="
    return 0
  fi

  local ckpt_path="${EXP_ROOT}/${src_arm_id}/best.pt"
  if [[ ! -f "${ckpt_path}" ]]; then
    ckpt_path="${EXP_ROOT}/${src_arm_id}/last.pt"
  fi
  if [[ ! -f "${ckpt_path}" ]]; then
    echo "[WARN] Cannot evaluate ${ens_arm_id}: missing baseline checkpoint in ${EXP_ROOT}/${src_arm_id}"
    return 0
  fi

  dataset_paths_and_steps "${ds}" "demol" "${BUDGET_PROFILE}"
  echo "== [EVAL] ${ens_arm_id}: Equal-compute K=${ENSEMBLE_K} conformer ensemble on ${ckpt_path} =="
  run_launcher "${NPROC}" "${MASTER_PORT}" \
    evaluate \
    --checkpoint "${ckpt_path}" \
    --cache "${ARM_CACHE}" \
    --plans "${ARM_PLANS}" \
    --split-variant "${ARM_SPLIT_VARIANT}" \
    --batch-size "${ARM_BATCH}" \
    --num-workers "${ARM_WORKERS}" \
    --ensemble-k "${ENSEMBLE_K}" \
    --seed "${cur_seed}" \
    --device "${DEVICE}" \
    --write-arm-dir "${ens_dir}" \
    --suite-role "baseline_ens" \
    --suite-dataset "${ds}"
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

vanilla_flags_for_track() {
  local tr="$1"
  if [[ "${tr}" == "demol" ]]; then
    echo "--set-refine n_rounds=0 --set-model bond_ic_feats=false --set-model tors_dual_channel=false"
  else
    echo "--set-refine n_rounds=0 --set-model use_atom_ic_feats=false --set-model use_equivariant_readout=false"
  fi
}

# --- Step 4: Run Table 1 Main Benchmark Matrix ---
for raw_seed in "${SEED_LIST[@]}"; do
  cur_seed="$(echo "${raw_seed}" | tr -d '[:space:]')"
  [[ -z "${cur_seed}" ]] && continue

  for pair in ${ACTIVE_PAIRS[@]+"${ACTIVE_PAIRS[@]}"}; do
    tr="${pair%%:*}"
    ds="${pair##*:}"
    oracle_id="$(format_arm_id "E0_oracle_${tr}_${ds}" "${cur_seed}")"
    vanilla_id="$(format_arm_id "E0_vanilla_${tr}_${ds}" "${cur_seed}")"
    base_id="$(format_arm_id "E0_${tr}_${ds}" "${cur_seed}")"
    ens_id="$(format_arm_id "E0ens${ENSEMBLE_K}_${tr}_${ds}" "${cur_seed}")"
    main_prefix="$( [[ "${tr}" == "demol" ]] && echo "E1" || echo "E3" )"
    main_id="$(format_arm_id "${main_prefix}_${tr}_${ds}" "${cur_seed}")"

    read -r -a v_flags <<< "$(vanilla_flags_for_track "${tr}")"

    # Optional PCQ DFT-Oracle reference arm (opt-in via WITH_ORACLE=1)
    if [[ "${WITH_ORACLE}" == "1" && "${tr}" == "demol" && "${ds}" == "pcq" ]]; then
      run_single_arm "${oracle_id}" "${tr}" "${ds}" "oracle" "${cur_seed}" "${NPROC}" "${MASTER_PORT}" \
        --input-geom "dft" --set-refine "n_rounds=0"
      refresh_main_table
    fi

    # Primary R=0 paper baseline || R=3 ChemFix main arm
    ens_source_id="${vanilla_id}"
    if [[ "${CONCURRENT_BASELINE}" == "1" && "${WITH_VANILLA_PAPER_BASELINE}" == "1" ]]; then
      if (( NNODES > 1 )); then
        echo "[ERROR] CONCURRENT_BASELINE=1 split-GPU mode is for single-node runs (NNODES=1)." >&2
        exit 1
      fi
      auto_split_devices
      nproc_r0="$(count_csv_items "${DEVICES_R0}")"
      nproc_r3="$(count_csv_items "${DEVICES_R3}")"
      port_r0="${MASTER_PORT}"
      port_r3=$(( MASTER_PORT + 1 ))

      echo "== [CONCURRENT] Launching ${vanilla_id} (GPUs=${DEVICES_R0}) || ${main_id} (GPUs=${DEVICES_R3}) =="
      (
        export CUDA_VISIBLE_DEVICES="${DEVICES_R0}"
        run_single_arm "${vanilla_id}" "${tr}" "${ds}" "vanilla_baseline" "${cur_seed}" "${nproc_r0}" "${port_r0}" \
          "${v_flags[@]}"
      ) &
      pid_r0=$!

      (
        export CUDA_VISIBLE_DEVICES="${DEVICES_R3}"
        run_single_arm "${main_id}" "${tr}" "${ds}" "main" "${cur_seed}" "${nproc_r3}" "${port_r3}" \
          --set-refine "n_rounds=3" --set-refine "head_type=basin"
      ) &
      pid_r3=$!

      rc_r0=0
      rc_r3=0
      wait "${pid_r0}" || rc_r0=$?
      wait "${pid_r3}" || rc_r3=$?
      if (( rc_r0 != 0 || rc_r3 != 0 )); then
        echo "[ERROR] Concurrent pair failed (${vanilla_id} rc=${rc_r0}, ${main_id} rc=${rc_r3})." >&2
        refresh_main_table || true
        exit 1
      fi
      if [[ "${WITH_IC_R0_IN_MAIN}" == "1" ]]; then
        run_single_arm "${base_id}" "${tr}" "${ds}" "baseline" "${cur_seed}" "${NPROC}" "${MASTER_PORT}" \
          --set-refine "n_rounds=0"
        ens_source_id="${base_id}"
      fi
      refresh_main_table
    else
      if [[ "${WITH_VANILLA_PAPER_BASELINE}" == "1" ]]; then
        run_single_arm "${vanilla_id}" "${tr}" "${ds}" "vanilla_baseline" "${cur_seed}" "${NPROC}" "${MASTER_PORT}" \
          "${v_flags[@]}"
        refresh_main_table
      fi
      if [[ "${WITH_IC_R0_IN_MAIN}" == "1" || "${WITH_VANILLA_PAPER_BASELINE}" != "1" ]]; then
        run_single_arm "${base_id}" "${tr}" "${ds}" "baseline" "${cur_seed}" "${NPROC}" "${MASTER_PORT}" \
          --set-refine "n_rounds=0"
        ens_source_id="${base_id}"
        refresh_main_table
      fi
      run_single_arm "${main_id}" "${tr}" "${ds}" "main" "${cur_seed}" "${NPROC}" "${MASTER_PORT}" \
        --set-refine "n_rounds=3" --set-refine "head_type=basin"
      refresh_main_table
    fi

    # Equal-compute K=4 conformer ensemble on R=0 checkpoint (0 training steps)
    if [[ "${WITH_ENSEMBLE_BASELINE}" == "1" ]]; then
      run_ensemble_eval_arm "${ens_id}" "${ens_source_id}" "${ds}" "${cur_seed}"
      refresh_main_table
    fi

    # Optional QM9 full 12-property breakdown (GotenNet Table 1 protocol)
    if [[ "${ds}" == "qm9" && "${tr}" == "goten" && "${QM9_TARGETS}" != "gap" ]]; then
      IFS=',' read -r -a QM9_TGT_LIST <<< "${QM9_TARGETS}"
      for raw_tgt in "${QM9_TGT_LIST[@]}"; do
        tgt="$(echo "${raw_tgt}" | tr -d '[:space:]')"
        [[ -z "${tgt}" || "${tgt}" == "gap" ]] && continue
        tgt_van_id="$(format_arm_id "E0_vanilla_goten_qm9_${tgt}" "${cur_seed}")"
        tgt_main_id="$(format_arm_id "E3_goten_qm9_${tgt}" "${cur_seed}")"
        run_single_arm "${tgt_van_id}" "goten" "qm9" "vanilla_baseline" "${cur_seed}" "${NPROC}" "${MASTER_PORT}" \
          --target "${tgt}" "${v_flags[@]}"
        run_single_arm "${tgt_main_id}" "goten" "qm9" "main" "${cur_seed}" "${NPROC}" "${MASTER_PORT}" \
          --target "${tgt}" --set-refine "n_rounds=3" --set-refine "head_type=basin"
        refresh_main_table
      done
    fi
  done
done

# --- Step 5: Run Table 2 Core Component Ablation Study (8 Arms = 2 Anchors + 3 Themes x 2, Locked 100k Budget) ---
if [[ "${WITH_ABLATIONS}" == "1" ]]; then
  ab_seed="$(echo "${SEED_LIST[0]}" | tr -d '[:space:]')"
  tr="${ABLATION_TRACK}"
  ds="${ABLATION_DATASET}"
  if [[ "${tr}" == "goten" && "${GOTEN_READY}" != "1" ]]; then
    echo "[WARN] Skipping ablations on goten because Track B dependencies are not installed."
  elif csv_contains "${TRACKS}" "${tr}" && csv_contains "${DATASETS}" "${ds}"; then
    CURRENT_PROFILE="${ABLATION_BUDGET_PROFILE}"
    read -r -a ab_v_flags <<< "$(vanilla_flags_for_track "${tr}")"

    # [Reference Anchors] Vanilla DeMol (R=0) vs DeMol + ChemFix Full (R=3)
    run_single_arm "$(format_arm_id "E20_vanilla_${tr}_${ds}" "${ab_seed}")" "${tr}" "${ds}" "ablation" "${ab_seed}" "${NPROC}" "${MASTER_PORT}" \
      "${ab_v_flags[@]}"
    refresh_main_table

    run_single_arm "$(format_arm_id "E20_ref_r3_${tr}_${ds}" "${ab_seed}")" "${tr}" "${ds}" "ablation" "${ab_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "head_type=basin"
    refresh_main_table

    # [Theme 1: Head & Surgery Paradigm] Continuous Torsion Head vs Free 3D Cartesian Head
    run_single_arm "$(format_arm_id "E2a_${tr}_${ds}_cont" "${ab_seed}")" "${tr}" "${ds}" "ablation" "${ab_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "head_type=cont"
    refresh_main_table

    run_single_arm "$(format_arm_id "E2a_${tr}_${ds}_cart" "${ab_seed}")" "${tr}" "${ds}" "ablation" "${ab_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "head_type=cartesian"
    refresh_main_table

    # [Theme 2: Soft-Plane Geometric Coverage] ① Conjugated Only (11.5%) vs ①+②+③ Acyclic Only (w/o ④ Ring)
    run_single_arm "$(format_arm_id "E2b_${tr}_${ds}_cov_conj" "${ab_seed}")" "${tr}" "${ds}" "ablation" "${ab_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "active_plane_types=1"
    refresh_main_table

    run_single_arm "$(format_arm_id "E2b_${tr}_${ds}_cov_acyclic" "${ab_seed}")" "${tr}" "${ds}" "ablation" "${ab_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "active_plane_types=1,2,3"
    refresh_main_table

    # [Theme 3: End-to-End Closed-Loop Coupling] w/o Iterative Surgery (Static Chiral IC R=0) vs Two-Stage Open-Loop
    run_single_arm "$(format_arm_id "E20_ref_r0_${tr}_${ds}" "${ab_seed}")" "${tr}" "${ds}" "ablation" "${ab_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=0"
    refresh_main_table

    run_single_arm "$(format_arm_id "E2c_${tr}_${ds}_openloop" "${ab_seed}")" "${tr}" "${ds}" "ablation" "${ab_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "detach_inter_rounds=true" --set-refine "detach_final_pos=true"
    refresh_main_table

    unset CURRENT_PROFILE
  fi
fi

# --- Step 6: Run Table 3 Hyperparameter Analysis on Refinement Rounds R in {0, 1, 2, 3, 4} (Locked 100k Budget) ---
if [[ "${WITH_HYPERPARAM}" == "1" ]]; then
  hp_seed="$(echo "${SEED_LIST[0]}" | tr -d '[:space:]')"
  tr="${ABLATION_TRACK}"
  ds="${ABLATION_DATASET}"
  if [[ "${tr}" == "goten" && "${GOTEN_READY}" != "1" ]]; then
    echo "[WARN] Skipping R hyperparameter sweep on goten because Track B dependencies are not installed."
  elif csv_contains "${TRACKS}" "${tr}" && csv_contains "${DATASETS}" "${ds}"; then
    CURRENT_PROFILE="${ABLATION_BUDGET_PROFILE}"

    # Ensure R=0 and R=3 anchors exist (auto-skipped at zero cost when WITH_ABLATIONS=1 already ran them)
    run_single_arm "$(format_arm_id "E20_ref_r0_${tr}_${ds}" "${hp_seed}")" "${tr}" "${ds}" "ablation" "${hp_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=0"
    refresh_main_table

    run_single_arm "$(format_arm_id "E3h_${tr}_${ds}_r1" "${hp_seed}")" "${tr}" "${ds}" "hyperparam" "${hp_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=1" --set-refine "head_type=basin"
    refresh_main_table

    run_single_arm "$(format_arm_id "E3h_${tr}_${ds}_r2" "${hp_seed}")" "${tr}" "${ds}" "hyperparam" "${hp_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=2" --set-refine "head_type=basin"
    refresh_main_table

    run_single_arm "$(format_arm_id "E20_ref_r3_${tr}_${ds}" "${hp_seed}")" "${tr}" "${ds}" "ablation" "${hp_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=3" --set-refine "head_type=basin"
    refresh_main_table

    run_single_arm "$(format_arm_id "E3h_${tr}_${ds}_r4" "${hp_seed}")" "${tr}" "${ds}" "hyperparam" "${hp_seed}" "${NPROC}" "${MASTER_PORT}" \
      --set-refine "n_rounds=4" --set-refine "head_type=basin"
    refresh_main_table

    unset CURRENT_PROFILE
  fi
fi

# --- Step 7: Final Table Summary ---
refresh_main_table

if [[ "${NODE_RANK}" == "0" && "${DRY_RUN}" != "1" ]]; then
  echo ""
  echo "== [DONE] Core Experiment Suite Tables & Manifest ready: =="
  echo "   Manifest : ${EXP_ROOT}/experiment_manifest.md"
  echo "   Markdown : ${EXP_ROOT}/main_table.md"
  echo "   CSV      : ${EXP_ROOT}/main_table.csv"
  echo "   JSON     : ${EXP_ROOT}/main_table.json"
fi
