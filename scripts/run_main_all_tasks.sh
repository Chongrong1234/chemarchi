#!/usr/bin/env bash
# Dual-Framework Full-Scale Single-Task Main-Method-Only Training & Zero-Training Internal Ablation Runner.
#
# Packages and trains our two closed-loop conformation refinement frameworks:
#   1. `ChemFix-GNN` (`--track chemfix_gnn`, 基于图网络的构象修复框架)
#   2. `ChemFix-Transformer` (`--track chemfix_transformer`, 基于 Transformer 的构象修复框架)
#
# Strictly executes 100% NATIVE FROM-SCRATCH single-task training (`--target <task>`) across all 3 datasets
# (ZERO fine-tuning on QM9!):
#   1. PCQM4Mv2   (1 task: `gap` x 2 frameworks = 2 runs):
#        - `E1_chemfix_tf_pcq_gap`  (`configs/chemfix_transformer_pcq.json`, 1,500,000 steps)
#        - `E3_chemfix_gnn_pcq_gap` (`configs/chemfix_gnn_pcq.json`, 300,000 steps)
#   2. Molecule3D (GotenNet Table 2's 5 columns = Random `mu,homo,lumo,gap` + Scaffold `gap`, x 2 frameworks = 10 runs):
#        - `E3_chemfix_gnn_{m3d|m3d_scaffold}_{tgt}` (`configs/chemfix_gnn_m3d.json`, 300,000 steps)
#        - `E1_chemfix_tf_{m3d|m3d_scaffold}_{tgt}`  (`configs/chemfix_transformer_m3d.json`, 300,000 steps, native M3D scratch)
#        (Set `FULL_SCAFFOLD_4TASKS=1` to also run `mu,homo,lumo` on Scaffold.)
#   3. QM9        (All 12 tasks `mu..cv` x 2 frameworks = 24 runs, 100% NATIVE FROM-SCRATCH, ZERO fine-tuning):
#        - `E3_chemfix_gnn_qm9_{tgt}` (`configs/chemfix_gnn_qm9.json`, 500,000 steps, batch 32)
#        - `E1_chemfix_tf_qm9_{tgt}`  (`configs/chemfix_transformer_qm9.json`, 300,000 steps, batch 64)
#   4. Zero-Training Module-Internal Ablations (0 new trainings!):
#        - Evaluates all 18 internal module ablations on trained `best.pt` via `scripts/run_internal_ablations.sh`.
#
# Environment variables:
#   EXP_ROOT              Output directory for all single-task main runs (default: outputs/main_all_tasks)
#   DATA_ROOT             Dataset cache root (default: data)
#   FRAMEWORKS            Comma-separated frameworks: chemfix_gnn,chemfix_transformer (default: both)
#   DATASETS              Comma-separated datasets: pcq,m3d,m3d_scaffold,qm9 (default: pcq,m3d,m3d_scaffold,qm9)
#   TASKS_FILTER          Optional comma-separated subset of tasks (default: empty = ALL tasks per dataset)
#   FULL_SCAFFOLD_4TASKS  1 to run all 4 tasks on M3D Scaffold instead of GotenNet Table 2 gap-only (default: 0)
#   BUDGET_PROFILE        paper (full scale, default) | stage_a
#   SEEDS                 Comma-separated seeds (default: 42)
#   NPROC_PER_NODE        GPUs per node for torchrun DDP (default: auto-detected GPU count or 1)
#   PER_GPU_BATCH         Per-GPU micro-batch for PCQ & M3D (default: 32; global batch locked to 1024)
#   QM9_GNN_BATCH         Global batch for ChemFix-GNN on QM9 (default: 32, matching official GotenNet qm9.yaml)
#   QM9_TF_BATCH          Global batch for ChemFix-Transformer on QM9 (default: 64)
#   NUM_WORKERS           DataLoader workers per rank (default: 4)
#   RUN_ZERO_ABLATIONS    1 to run 0-training internal ablations after training (default: 1)
#   LIST_ONLY             1 to print the complete manifest table and exit without touching disk (default: 0)
#   DRY_RUN               1 to verify every single config/model/readout with --dry-run (default: 0)
#   PYTHON_BIN            Python interpreter (default: python3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

EXP_ROOT="${EXP_ROOT:-outputs/main_all_tasks}"
DATA_ROOT="${DATA_ROOT:-data}"
FRAMEWORKS="${FRAMEWORKS:-chemfix_gnn,chemfix_transformer}"
DATASETS="${DATASETS:-pcq,m3d,m3d_scaffold,qm9}"
TASKS_FILTER="${TASKS_FILTER:-}"
FULL_SCAFFOLD_4TASKS="${FULL_SCAFFOLD_4TASKS:-0}"
BUDGET_PROFILE="${BUDGET_PROFILE:-paper}"
SEEDS="${SEEDS:-42}"
PER_GPU_BATCH="${PER_GPU_BATCH:-32}"
QM9_GNN_BATCH="${QM9_GNN_BATCH:-32}"
QM9_TF_BATCH="${QM9_TF_BATCH:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RUN_ZERO_ABLATIONS="${RUN_ZERO_ABLATIONS:-1}"
LIST_ONLY="${LIST_ONLY:-0}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${LIST_ONLY}" == "1" ]]; then
  ABL_FLAG=()
  if [[ "${RUN_ZERO_ABLATIONS}" != "1" ]]; then
    ABL_FLAG+=( --no-ablations )
  fi
  "${PYTHON_BIN}" -m chemfix manifest \
    --suite-mode main_all_tasks \
    --budget-profile "${BUDGET_PROFILE}" \
    --seeds "${SEEDS}" \
    --exp-root "${EXP_ROOT}" \
    ${ABL_FLAG[@]+"${ABL_FLAG[@]}"}
  exit 0
fi

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NPROC_PER_NODE="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
    [[ "${NPROC_PER_NODE}" -lt 1 ]] && NPROC_PER_NODE=1
  else
    NPROC_PER_NODE=1
  fi
fi

# Lock global effective batch size = 1024 for PCQ & M3D regardless of GPU count
GLOBAL_BATCH=1024
DENOM=$(( NPROC_PER_NODE * PER_GPU_BATCH ))
ACCUM_1024=$(( (GLOBAL_BATCH + DENOM - 1) / DENOM ))
(( ACCUM_1024 < 1 )) && ACCUM_1024=1

# Lock global effective batch sizes for QM9 native scratch runs
if (( NPROC_PER_NODE >= QM9_GNN_BATCH )); then
  QM9_GNN_PER_GPU=1
else
  QM9_GNN_PER_GPU=$(( QM9_GNN_BATCH / NPROC_PER_NODE ))
fi
(( QM9_GNN_PER_GPU < 1 )) && QM9_GNN_PER_GPU=1

if (( NPROC_PER_NODE >= QM9_TF_BATCH )); then
  QM9_TF_PER_GPU=1
else
  QM9_TF_PER_GPU=$(( QM9_TF_BATCH / NPROC_PER_NODE ))
fi
(( QM9_TF_PER_GPU < 1 )) && QM9_TF_PER_GPU=1

if [[ "${BUDGET_PROFILE}" == "paper" ]]; then
  PCQ_TF_STEPS=1500000
  PCQ_TF_WARMUP=150000
  PCQ_GNN_STEPS=300000
  PCQ_GNN_WARMUP=10000
  M3D_STEPS=300000
  M3D_GNN_WARMUP=10000
  M3D_TF_WARMUP=30000
  QM9_GNN_STEPS=500000
  QM9_GNN_WARMUP=10000
  QM9_TF_STEPS=300000
  QM9_TF_WARMUP=30000
else
  PCQ_TF_STEPS=100000
  PCQ_TF_WARMUP=10000
  PCQ_GNN_STEPS=100000
  PCQ_GNN_WARMUP=10000
  M3D_STEPS=100000
  M3D_GNN_WARMUP=10000
  M3D_TF_WARMUP=10000
  QM9_GNN_STEPS=40000
  QM9_GNN_WARMUP=4000
  QM9_TF_STEPS=40000
  QM9_TF_WARMUP=4000
fi

if [[ "${DRY_RUN}" == "1" ]] || (( NPROC_PER_NODE <= 1 )); then
  LAUNCH=( "${PYTHON_BIN}" -m chemfix )
else
  LAUNCH=( torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" -m chemfix )
fi

framework_enabled() {
  [[ ",${FRAMEWORKS}," == *",$1,"* ]]
}

task_enabled() {
  local t="$1"
  if [[ -z "${TASKS_FILTER}" ]]; then
    return 0
  fi
  [[ ",${TASKS_FILTER}," == *",${t},"* ]]
}

dataset_enabled() {
  local d="$1"
  [[ ",${DATASETS}," == *",${d},"* ]]
}

arm_id_for() {
  local base="$1"
  local seed="$2"
  if [[ "${SEEDS}" == *","* ]]; then
    echo "${base}_s${seed}"
  else
    echo "${base}"
  fi
}

run_single_task_main() {
  local arm_id="$1"
  local track="$2"
  local ds_tag="$3"
  local target="$4"
  local cfg_path="$5"
  local cache_dir="$6"
  local plans_dir="$7"
  local split_var="$8"
  local steps="$9"
  local warmup="${10}"
  local bsz="${11}"
  local accum="${12}"
  local seed="${13}"
  shift 13

  local out_dir="${EXP_ROOT}/${arm_id}"
  if [[ "${DRY_RUN}" != "1" && -f "${out_dir}/final_metrics.json" ]]; then
    echo "== [SKIP] ${arm_id} already completed (${out_dir}/final_metrics.json) =="
    return 0
  fi

  local resume_flags=()
  if [[ "${DRY_RUN}" != "1" && -f "${out_dir}/last.pt" ]]; then
    echo "== [RESUME] ${arm_id} resuming from ${out_dir}/last.pt =="
    resume_flags+=( --resume "${out_dir}/last.pt" )
  fi

  local dry_flags=()
  if [[ "${DRY_RUN}" == "1" ]]; then
    dry_flags+=( --dry-run )
  fi

  echo "== [TRAIN Framework=${track} R=3 | ${ds_tag} | target=${target}] -> ${out_dir} (steps=${steps}) =="
  "${LAUNCH[@]}" train \
    --track "${track}" \
    --config "${REPO_ROOT}/${cfg_path}" \
    --cache "${cache_dir}" \
    --plans "${plans_dir}" \
    --target "${target}" \
    --split-variant "${split_var}" \
    --input-geom rdkit \
    --eval-input-geom rdkit \
    --out-dir "${out_dir}" \
    --suite-role main \
    --suite-dataset "${ds_tag}" \
    --set-train "total_steps=${steps}" \
    --set-train "warmup_steps=${warmup}" \
    --set-train "batch_size=${bsz}" \
    --set-train "accum_steps=${accum}" \
    --set-train "num_workers=${NUM_WORKERS}" \
    --set-train "seed=${seed}" \
    --set-refine "enabled=true" \
    --set-refine "n_rounds=3" \
    --set-refine "head_type=basin" \
    ${resume_flags[@]+"${resume_flags[@]}"} \
    ${dry_flags[@]+"${dry_flags[@]}"} \
    "$@"

  if [[ "${DRY_RUN}" != "1" ]]; then
    "${PYTHON_BIN}" -m chemfix summarize --exp-root "${EXP_ROOT}" >/dev/null || true
  fi
}

mkdir -p "${EXP_ROOT}"

PCQ_TASKS=( gap )
M3D_RANDOM_TASKS=( mu homo lumo gap )
if [[ "${FULL_SCAFFOLD_4TASKS}" == "1" ]]; then
  M3D_SCAF_TASKS=( mu homo lumo gap )
else
  M3D_SCAF_TASKS=( gap )
fi
QM9_TASKS=( mu alpha homo lumo gap r2 zpve u0 u298 h298 g298 cv )

IFS=',' read -r -a SEED_ARRAY <<< "${SEEDS}"
for raw_seed in "${SEED_ARRAY[@]}"; do
  seed="$(echo "${raw_seed}" | tr -d '[:space:]')"
  [[ -z "${seed}" ]] && continue

  # -------------------------------------------------------------------------
  # 1. PCQM4Mv2 (gap) — ChemFix-Transformer & ChemFix-GNN
  # -------------------------------------------------------------------------
  if dataset_enabled "pcq"; then
    for tgt in "${PCQ_TASKS[@]}"; do
      task_enabled "${tgt}" || continue
      if framework_enabled "chemfix_transformer"; then
        run_single_task_main \
          "$(arm_id_for "E1_chemfix_tf_pcq_${tgt}" "${seed}")" "chemfix_transformer" "pcq" "${tgt}" \
          "configs/chemfix_transformer_pcq.json" \
          "${DATA_ROOT}/pcq_pairs_cache" "${DATA_ROOT}/pcq_pairs_plans" \
          "default" "${PCQ_TF_STEPS}" "${PCQ_TF_WARMUP}" "${PER_GPU_BATCH}" "${ACCUM_1024}" "${seed}"
      fi
      if framework_enabled "chemfix_gnn"; then
        run_single_task_main \
          "$(arm_id_for "E3_chemfix_gnn_pcq_${tgt}" "${seed}")" "chemfix_gnn" "pcq" "${tgt}" \
          "configs/chemfix_gnn_pcq.json" \
          "${DATA_ROOT}/pcq_pairs_cache" "${DATA_ROOT}/pcq_pairs_plans" \
          "default" "${PCQ_GNN_STEPS}" "${PCQ_GNN_WARMUP}" "${PER_GPU_BATCH}" "${ACCUM_1024}" "${seed}"
      fi
    done
  fi

  # -------------------------------------------------------------------------
  # 2. Molecule3D GotenNet-Table-2 Columns — ChemFix-GNN & ChemFix-Transformer (100% Native M3D Scratch)
  # -------------------------------------------------------------------------
  if dataset_enabled "m3d"; then
    for tgt in "${M3D_RANDOM_TASKS[@]}"; do
      task_enabled "${tgt}" || continue
      if framework_enabled "chemfix_gnn"; then
        run_single_task_main \
          "$(arm_id_for "E3_chemfix_gnn_m3d_${tgt}" "${seed}")" "chemfix_gnn" "m3d" "${tgt}" \
          "configs/chemfix_gnn_m3d.json" \
          "${DATA_ROOT}/m3d_pairs_cache" "${DATA_ROOT}/m3d_pairs_plans" \
          "random" "${M3D_STEPS}" "${M3D_GNN_WARMUP}" "${PER_GPU_BATCH}" "${ACCUM_1024}" "${seed}"
      fi
      if framework_enabled "chemfix_transformer"; then
        run_single_task_main \
          "$(arm_id_for "E1_chemfix_tf_m3d_${tgt}" "${seed}")" "chemfix_transformer" "m3d" "${tgt}" \
          "configs/chemfix_transformer_m3d.json" \
          "${DATA_ROOT}/m3d_pairs_cache" "${DATA_ROOT}/m3d_pairs_plans" \
          "random" "${M3D_STEPS}" "${M3D_TF_WARMUP}" "${PER_GPU_BATCH}" "${ACCUM_1024}" "${seed}"
      fi
    done
  fi

  if dataset_enabled "m3d_scaffold"; then
    for tgt in "${M3D_SCAF_TASKS[@]}"; do
      task_enabled "${tgt}" || continue
      if framework_enabled "chemfix_gnn"; then
        run_single_task_main \
          "$(arm_id_for "E3_chemfix_gnn_m3d_scaffold_${tgt}" "${seed}")" "chemfix_gnn" "m3d_scaffold" "${tgt}" \
          "configs/chemfix_gnn_m3d.json" \
          "${DATA_ROOT}/m3d_pairs_cache" "${DATA_ROOT}/m3d_pairs_plans" \
          "scaffold" "${M3D_STEPS}" "${M3D_GNN_WARMUP}" "${PER_GPU_BATCH}" "${ACCUM_1024}" "${seed}"
      fi
      if framework_enabled "chemfix_transformer"; then
        run_single_task_main \
          "$(arm_id_for "E1_chemfix_tf_m3d_scaffold_${tgt}" "${seed}")" "chemfix_transformer" "m3d_scaffold" "${tgt}" \
          "configs/chemfix_transformer_m3d.json" \
          "${DATA_ROOT}/m3d_pairs_cache" "${DATA_ROOT}/m3d_pairs_plans" \
          "scaffold" "${M3D_STEPS}" "${M3D_TF_WARMUP}" "${PER_GPU_BATCH}" "${ACCUM_1024}" "${seed}"
      fi
    done
  fi

  # -------------------------------------------------------------------------
  # 3. QM9 (All 12 tasks) — Strictly 100% Native From-Scratch (ZERO Fine-Tuning!)
  # -------------------------------------------------------------------------
  if dataset_enabled "qm9"; then
    for tgt in "${QM9_TASKS[@]}"; do
      task_enabled "${tgt}" || continue
      if framework_enabled "chemfix_gnn"; then
        run_single_task_main \
          "$(arm_id_for "E3_chemfix_gnn_qm9_${tgt}" "${seed}")" "chemfix_gnn" "qm9" "${tgt}" \
          "configs/chemfix_gnn_qm9.json" \
          "${DATA_ROOT}/qm9_pairs_cache" "${DATA_ROOT}/qm9_pairs_plans" \
          "default" "${QM9_GNN_STEPS}" "${QM9_GNN_WARMUP}" "${QM9_GNN_PER_GPU}" "1" "${seed}"
      fi
      if framework_enabled "chemfix_transformer"; then
        run_single_task_main \
          "$(arm_id_for "E1_chemfix_tf_qm9_${tgt}" "${seed}")" "chemfix_transformer" "qm9" "${tgt}" \
          "configs/chemfix_transformer_qm9.json" \
          "${DATA_ROOT}/qm9_pairs_cache" "${DATA_ROOT}/qm9_pairs_plans" \
          "default" "${QM9_TF_STEPS}" "${QM9_TF_WARMUP}" "${QM9_TF_PER_GPU}" "1" "${seed}"
      fi
    done
  fi
done

# -------------------------------------------------------------------------
# 4. Zero-Training Module-Internal Ablation Suite (0 new trainings!)
# -------------------------------------------------------------------------
if [[ "${RUN_ZERO_ABLATIONS}" == "1" && "${DRY_RUN}" != "1" ]]; then
  FIRST_SEED="${SEED_ARRAY[0]// /}"
  GNN_QM9_CKPT="${EXP_ROOT}/$(arm_id_for "E3_chemfix_gnn_qm9_gap" "${FIRST_SEED}")/best.pt"
  TF_QM9_CKPT="${EXP_ROOT}/$(arm_id_for "E1_chemfix_tf_qm9_gap" "${FIRST_SEED}")/best.pt"
  TF_PCQ_CKPT="${EXP_ROOT}/$(arm_id_for "E1_chemfix_tf_pcq_gap" "${FIRST_SEED}")/best.pt"
  for spec in \
    "${GNN_QM9_CKPT}:qm9:${DATA_ROOT}/qm9_pairs_cache:${DATA_ROOT}/qm9_pairs_plans:internal_ablations_chemfix_gnn_qm9" \
    "${TF_QM9_CKPT}:qm9:${DATA_ROOT}/qm9_pairs_cache:${DATA_ROOT}/qm9_pairs_plans:internal_ablations_chemfix_tf_qm9" \
    "${TF_PCQ_CKPT}:pcq:${DATA_ROOT}/pcq_pairs_cache:${DATA_ROOT}/pcq_pairs_plans:internal_ablations_chemfix_tf_pcq"; do
    IFS=':' read -r ckpt_p ds_t c_dir p_dir out_sub <<< "${spec}"
    if [[ -f "${ckpt_p}" ]]; then
      CKPT="${ckpt_p}" \
      CACHE_DIR="${c_dir}" \
      PLANS_DIR="${p_dir}" \
      DATASET_TAG="${ds_t}" \
      OUT_ROOT="${EXP_ROOT}/${out_sub}" \
      NPROC_PER_NODE="${NPROC_PER_NODE}" \
      PYTHON_BIN="${PYTHON_BIN}" \
      bash "${REPO_ROOT}/scripts/run_internal_ablations.sh"
    fi
  done
fi

if [[ "${DRY_RUN}" != "1" ]]; then
  "${PYTHON_BIN}" -m chemfix summarize --exp-root "${EXP_ROOT}"
fi
