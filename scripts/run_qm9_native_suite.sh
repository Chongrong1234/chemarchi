#!/usr/bin/env bash
# Main Table III: QM9 12-Property Pure Native From-Scratch RDKit Benchmark Runner (Zero Fine-Tuning, Zero Test-Time DFT).
#
# Protocol (100% Aligned with Molecule3D Main Table II & DeMol/PCQ Single-Conformer RDKit Eval — Zero MMFF Screening):
#   - Zero Cross-Dataset Fine-Tuning:
#       ZERO pretrain-then-finetune experiments (no PCQ->QM9 transfer, no Uni-Mol/Uni-Mol2 fine-tuning,
#       no SSL/pretrain checkpoints). Every model is trained 100% natively from scratch on QM9's
#       GotenNet zero-leakage split (130,831 clean GDB-9 molecules, seed=1, 3,054 uncharacterized excluded).
#   - RDKit Conformer Protocol:
#       Single deterministic RDKit conformer (`--rdkit-conformer-mode demol_single`, `num_confs=1`:
#       `EmbedMolecule(seed=42)` + single-conformer local relaxation, ZERO multi-conformer MMFF energy
#       screening/selection).
#   - External 3D Baselines (`schnet..visnet`, `goten_r0` + 0-train `goten_ens4`, `demol_r0`):
#       Trained on QM9 official DFT equilibrium geometries (`--input-geom dft`), validated (checkpoint
#       selection) and tested strictly on DeMol-aligned single-conformer RDKit geometries
#       (`--eval-input-geom rdkit`, zero test-time DFT!).
#   - 2D Baseline (`gin_vn`):
#       Uses 2D molecular topology only (`--input-geom rdkit --eval-input-geom rdkit`).
#   - Our Dual Conformation Refinement Frameworks (`chemfix_gnn`, `chemfix_transformer`, R=3):
#       Trained on single-conformer RDKit inputs (`--input-geom rdkit`, zero MMFF screening) using
#       training-set DFT plane/basin labels as closed-loop geometric supervision, and evaluated strictly
#       on single-conformer RDKit inputs (`--eval-input-geom rdkit`).
#
# Supported method tokens in `MODELS`:
#   - Tier 0 (0-Train Official HF DFT->RDKit Conformational Tax Probe): `goten_hf_probe`
#   - Tier A (Native Scratch 2D Topology Baseline): `gin_vn`
#   - Tier B (External 3D Invariant & Equivariant Baselines: QM9 DFT-Train -> RDKit-Eval):
#       `schnet`, `dimenetpp`, `spherenet`, `comenet`, `painn`, `et`, `leftnet`,
#       `tensornet`, `visnet`, `goten_r0` (+ 0-train `goten_ens4`), `demol_r0`
#   - Tier C (Our Dual Conformation Refinement Frameworks: RDKit-Train + DFT-Supervision -> RDKit-Eval):
#       `chemfix_gnn` (Graph-Network Conformation Refinement Framework),
#       `chemfix_transformer` (Transformer Conformation Refinement Framework)
#
# Environment variables:
#   EXP_ROOT        Output experiment root (default: outputs/main_all_tasks)
#   DATA_ROOT       Data root containing qm9_pairs_cache & qm9_pairs_plans (default: data)
#   MODEL_TIER      full (all 15 native methods, default) | core | ours_only
#   MODELS          Explicit comma-separated override of native method tokens
#   TASKS_FILTER    Optional comma-separated target filter (default: all 12 QM9 tasks)
#   BUDGET_PROFILE  paper (500k GNN / 300k Transformer steps, default) | stage_a (40k steps)
#   SEEDS           Comma-separated seeds (default: 42)
#   NPROC_PER_NODE  GPUs per node for torchrun DDP (default: auto-detected or 1)
#   QM9_GNN_BATCH   Global batch for GNN/3D tracks on QM9 (default: 32, matching official GotenNet qm9.yaml)
#   QM9_TF_BATCH    Global batch for Transformer track on QM9 (default: 64)
#   NUM_WORKERS     DataLoader workers per rank (default: 4)
#   STRICT_DEPS     1 to fail instead of skipping optional uninstalled external packages (default: 0)
#   LIST_ONLY       1 to print the native QM9 manifest and exit (default: 0)
#   DRY_RUN         1 to verify all configs via --dry-run (default: 0)
#   PYTHON_BIN      Python interpreter (default: python3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

EXP_ROOT="${EXP_ROOT:-outputs/main_all_tasks}"
DATA_ROOT="${DATA_ROOT:-data}"
MODEL_TIER="${MODEL_TIER:-full}"
MODELS="${MODELS:-}"
TASKS_FILTER="${TASKS_FILTER:-}"
BUDGET_PROFILE="${BUDGET_PROFILE:-paper}"
SEEDS="${SEEDS:-42}"
QM9_GNN_BATCH="${QM9_GNN_BATCH:-32}"
QM9_TF_BATCH="${QM9_TF_BATCH:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
STRICT_DEPS="${STRICT_DEPS:-0}"
LIST_ONLY="${LIST_ONLY:-0}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${LIST_ONLY}" == "1" ]]; then
  "${PYTHON_BIN}" -m chemfix manifest \
    --suite-mode qm9_native_main \
    --budget-profile "${BUDGET_PROFILE}" \
    --seeds "${SEEDS}" \
    --exp-root "${EXP_ROOT}"
  exit 0
fi

if [[ -z "${MODELS}" ]]; then
  case "${MODEL_TIER}" in
    core)
      MODELS="goten_hf_probe,gin_vn,schnet,painn,et,tensornet,visnet,goten_r0,goten_ens4,demol_r0,chemfix_gnn,chemfix_transformer"
      ;;
    full)
      MODELS="goten_hf_probe,gin_vn,schnet,dimenetpp,spherenet,comenet,painn,et,leftnet,tensornet,visnet,goten_r0,goten_ens4,demol_r0,chemfix_gnn,chemfix_transformer"
      ;;
    ours_only)
      MODELS="chemfix_gnn,chemfix_transformer"
      ;;
    *)
      echo "[ERROR] Unknown MODEL_TIER='${MODEL_TIER}'. Choose from: core | full | ours_only." >&2
      exit 1
      ;;
  esac
fi

# Enforce strict zero-finetuning rule on QM9
if [[ ",${MODELS}," == *",unimol"* || ",${MODELS}," == *",pcq_ft"* || ",${MODELS}," == *",finetune"* ]]; then
  echo "[ERROR] QM9 strictly forbids pretrain-finetune experiments (zero fine-tuning policy: native scratch models only)." >&2
  exit 1
fi

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NPROC_PER_NODE="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
    [[ "${NPROC_PER_NODE}" -lt 1 ]] && NPROC_PER_NODE=1
  else
    NPROC_PER_NODE=1
  fi
fi

if (( NPROC_PER_NODE >= QM9_GNN_BATCH )); then
  GNN_PER_GPU=1
else
  GNN_PER_GPU=$(( QM9_GNN_BATCH / NPROC_PER_NODE ))
fi
(( GNN_PER_GPU < 1 )) && GNN_PER_GPU=1

if (( NPROC_PER_NODE >= QM9_TF_BATCH )); then
  TF_PER_GPU=1
else
  TF_PER_GPU=$(( QM9_TF_BATCH / NPROC_PER_NODE ))
fi
(( TF_PER_GPU < 1 )) && TF_PER_GPU=1

if [[ "${BUDGET_PROFILE}" == "paper" ]]; then
  QM9_GNN_STEPS=500000
  QM9_GNN_WARMUP=10000
  QM9_TF_STEPS=300000
  QM9_TF_WARMUP=30000
else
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

CACHE_DIR="${DATA_ROOT}/qm9_pairs_cache"
PLANS_DIR="${DATA_ROOT}/qm9_pairs_plans"
QM9_TASKS=( mu alpha homo lumo gap r2 zpve u0 u298 h298 g298 cv )

model_enabled() {
  [[ ",${MODELS}," == *",$1,"* ]]
}

task_enabled() {
  if [[ -z "${TASKS_FILTER}" ]]; then
    return 0
  fi
  [[ ",${TASKS_FILTER}," == *",$1,"* ]]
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

check_track_dep() {
  local tr="$1"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  if "${PYTHON_BIN}" -c "from chemfix.models import baseline_track_available; raise SystemExit(0 if baseline_track_available('${tr}') else 1)" 2>/dev/null; then
    return 0
  fi
  if [[ "${STRICT_DEPS}" == "1" ]]; then
    echo "[ERROR] Optional package for track '${tr}' is not installed (STRICT_DEPS=1)." >&2
    exit 1
  fi
  echo "== [SKIP-DEP] Track '${tr}' optional package not installed in ${PYTHON_BIN}; skipping =="
  return 1
}

run_external_qm9_task() {
  local track="$1"
  local tgt="$2"
  local seed="$3"

  task_enabled "${tgt}" || return 0
  check_track_dep "${track}" || return 0

  local arm_id
  arm_id="$(arm_id_for "E0_${track}_qm9_${tgt}" "${seed}")"
  local out_dir="${EXP_ROOT}/${arm_id}"

  if [[ "${DRY_RUN}" != "1" && -f "${out_dir}/final_metrics.json" ]]; then
    echo "== [SKIP] ${arm_id} already completed =="
    return 0
  fi

  local extra_flags=()
  if [[ "${DRY_RUN}" == "1" ]]; then
    extra_flags+=( --dry-run )
  elif [[ -f "${out_dir}/last.pt" ]]; then
    extra_flags+=( --resume "${out_dir}/last.pt" )
  fi

  local train_geom="dft"
  if [[ "${track}" == "gin_vn" ]]; then
    train_geom="rdkit"
  fi

  echo "== [QM9 Native Scratch Baseline (${train_geom^^}-Train -> RDKit-Eval) | ${track} | target=${tgt}] -> ${out_dir} =="
  "${LAUNCH[@]}" train \
    --track "${track}" \
    --preset base \
    --cache "${CACHE_DIR}" \
    --plans "${PLANS_DIR}" \
    --target "${tgt}" \
    --split-variant default \
    --input-geom "${train_geom}" \
    --eval-input-geom rdkit \
    --out-dir "${out_dir}" \
    --suite-role vanilla_baseline \
    --suite-dataset qm9 \
    --set-train "total_steps=${QM9_GNN_STEPS}" \
    --set-train "warmup_steps=${QM9_GNN_WARMUP}" \
    --set-train "batch_size=${GNN_PER_GPU}" \
    --set-train "accum_steps=1" \
    --set-train "num_workers=${NUM_WORKERS}" \
    --set-train "lr_schedule=plateau" \
    --set-train "lr=1e-4" \
    --set-train "seed=${seed}" \
    ${extra_flags[@]+"${extra_flags[@]}"}

  if [[ "${DRY_RUN}" != "1" ]]; then
    "${PYTHON_BIN}" -m chemfix summarize --exp-root "${EXP_ROOT}" >/dev/null || true
  fi
}

run_framework_qm9_task() {
  local arm_base="$1"
  local track="$2"
  local cfg_rel="$3"
  local role="$4"
  local rounds="$5"
  local tgt="$6"
  local steps="$7"
  local warmup="$8"
  local bsz="$9"
  local seed="${10}"
  shift 10

  task_enabled "${tgt}" || return 0
  local arm_id
  arm_id="$(arm_id_for "${arm_base}" "${seed}")"
  local out_dir="${EXP_ROOT}/${arm_id}"

  if [[ "${DRY_RUN}" != "1" && -f "${out_dir}/final_metrics.json" ]]; then
    echo "== [SKIP] ${arm_id} already completed =="
    return 0
  fi

  local extra_flags=()
  if [[ "${DRY_RUN}" == "1" ]]; then
    extra_flags+=( --dry-run )
  elif [[ -f "${out_dir}/last.pt" ]]; then
    extra_flags+=( --resume "${out_dir}/last.pt" )
  fi

  local enabled_str="true"
  local train_geom="rdkit"
  if (( rounds == 0 )); then
    enabled_str="false"
    train_geom="dft"
  fi

  echo "== [QM9 Native Scratch ${role} R=${rounds} (${train_geom^^}-Train -> RDKit-Eval) | ${track} | target=${tgt}] -> ${out_dir} =="
  "${LAUNCH[@]}" train \
    --track "${track}" \
    --config "${REPO_ROOT}/${cfg_rel}" \
    --cache "${CACHE_DIR}" \
    --plans "${PLANS_DIR}" \
    --target "${tgt}" \
    --split-variant default \
    --input-geom "${train_geom}" \
    --eval-input-geom rdkit \
    --out-dir "${out_dir}" \
    --suite-role "${role}" \
    --suite-dataset qm9 \
    --set-train "total_steps=${steps}" \
    --set-train "warmup_steps=${warmup}" \
    --set-train "batch_size=${bsz}" \
    --set-train "accum_steps=1" \
    --set-train "num_workers=${NUM_WORKERS}" \
    --set-train "seed=${seed}" \
    --set-refine "enabled=${enabled_str}" \
    --set-refine "n_rounds=${rounds}" \
    ${extra_flags[@]+"${extra_flags[@]}"} \
    "$@"

  if [[ "${DRY_RUN}" != "1" ]]; then
    "${PYTHON_BIN}" -m chemfix summarize --exp-root "${EXP_ROOT}" >/dev/null || true
  fi
}

mkdir -p "${EXP_ROOT}"

IFS=',' read -r -a SEED_ARRAY <<< "${SEEDS}"
for raw_seed in "${SEED_ARRAY[@]}"; do
  seed="$(echo "${raw_seed}" | tr -d '[:space:]')"
  [[ -z "${seed}" ]] && continue

  # 0. Tier 0: Zero-Training DFT->RDKit Conformational Tax Probe (official DFT-trained GotenNet on RDKit)
  if model_enabled "goten_hf_probe" && task_enabled "gap"; then
    PROBE_ID="$(arm_id_for "CKPT_goten_hf_qm9_gap" "${seed}")"
    if [[ "${DRY_RUN}" == "1" ]]; then
      "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_opensource_ckpts.py" \
        --backend goten_hf_qm9 \
        --cache "${CACHE_DIR}" --plans "${PLANS_DIR}" \
        --split test --suite-dataset qm9 \
        --write-arm-dir "${EXP_ROOT}/${PROBE_ID}" --dry-run
    elif "${PYTHON_BIN}" -c "import torch, huggingface_hub" 2>/dev/null; then
      [[ -f "${EXP_ROOT}/${PROBE_ID}/final_metrics.json" ]] || \
      "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_opensource_ckpts.py" \
        --backend goten_hf_qm9 \
        --cache "${CACHE_DIR}" --plans "${PLANS_DIR}" \
        --split test --suite-dataset qm9 \
        --write-arm-dir "${EXP_ROOT}/${PROBE_ID}" || true
    else
      echo "== [SKIP-DEP] torch/huggingface_hub not installed for goten_hf_probe =="
    fi
  fi

  # 1. Tier A & Tier B External Native Scratch 2D & 3D Models (12 tasks each)
  for ext_tr in gin_vn schnet dimenetpp spherenet comenet painn et leftnet tensornet visnet; do
    if model_enabled "${ext_tr}"; then
      for tgt in "${QM9_TASKS[@]}"; do
        run_external_qm9_task "${ext_tr}" "${tgt}" "${seed}"
      done
    fi
  done

  # 2. Tier B Native Unmodified GotenNet (R=0) + 0-Train K=4 Ensemble + Unmodified DeMol (R=0)
  if model_enabled "goten_r0"; then
    for tgt in "${QM9_TASKS[@]}"; do
      run_framework_qm9_task \
        "E0_vanilla_goten_qm9_${tgt}" "goten" "configs/chemfix_gnn_qm9.json" \
        "vanilla_baseline" 0 "${tgt}" "${QM9_GNN_STEPS}" "${QM9_GNN_WARMUP}" "${GNN_PER_GPU}" "${seed}" \
        --set-model "use_atom_ic_feats=false" --set-model "use_equivariant_readout=false" \
        --set-loss "geom_w_start=0.0" --set-loss "geom_w_end=0.0" \
        --set-loss "w_clash=0.0" --set-loss "r0_calib_w=0.0"
    done
  fi

  if model_enabled "goten_ens4" && [[ "${DRY_RUN}" != "1" ]]; then
    for tgt in "${QM9_TASKS[@]}"; do
      task_enabled "${tgt}" || continue
      SRC_CKPT="${EXP_ROOT}/$(arm_id_for "E0_vanilla_goten_qm9_${tgt}" "${seed}")/best.pt"
      ENS_DIR="${EXP_ROOT}/$(arm_id_for "E0ens4_goten_qm9_${tgt}" "${seed}")"
      if [[ -f "${SRC_CKPT}" && ! -f "${ENS_DIR}/final_metrics.json" ]]; then
        "${LAUNCH[@]}" evaluate \
          --checkpoint "${SRC_CKPT}" \
          --cache "${CACHE_DIR}" --plans "${PLANS_DIR}" \
          --target "${tgt}" --split test \
          --input-geom rdkit --ensemble-k 4 \
          --write-arm-dir "${ENS_DIR}" \
          --suite-role baseline_ens --suite-dataset qm9
      fi
    done
  fi

  if model_enabled "demol_r0"; then
    for tgt in "${QM9_TASKS[@]}"; do
      run_framework_qm9_task \
        "E0_vanilla_demol_qm9_${tgt}" "demol" "configs/chemfix_transformer_qm9.json" \
        "vanilla_baseline" 0 "${tgt}" "${QM9_TF_STEPS}" "${QM9_TF_WARMUP}" "${TF_PER_GPU}" "${seed}" \
        --set-model "tors_dual_channel=false" --set-model "bond_ic_feats=false" \
        --set-model "use_bond_repr_in_head=false" \
        --set-loss "geom_w_start=0.0" --set-loss "geom_w_end=0.0" \
        --set-loss "w_clash=0.0" --set-loss "r0_calib_w=0.0"
    done
  fi

  # 3. Tier C: Our Dual Conformation Refinement Frameworks (100% Native From-Scratch, Zero Fine-Tuning!)
  if model_enabled "chemfix_gnn" || model_enabled "goten_chemfix"; then
    for tgt in "${QM9_TASKS[@]}"; do
      run_framework_qm9_task \
        "E3_chemfix_gnn_qm9_${tgt}" "chemfix_gnn" "configs/chemfix_gnn_qm9.json" \
        "main" 3 "${tgt}" "${QM9_GNN_STEPS}" "${QM9_GNN_WARMUP}" "${GNN_PER_GPU}" "${seed}" \
        --set-refine "head_type=basin"
    done
  fi

  if model_enabled "chemfix_transformer" || model_enabled "demol_chemfix"; then
    for tgt in "${QM9_TASKS[@]}"; do
      run_framework_qm9_task \
        "E1_chemfix_tf_qm9_${tgt}" "chemfix_transformer" "configs/chemfix_transformer_qm9.json" \
        "main" 3 "${tgt}" "${QM9_TF_STEPS}" "${QM9_TF_WARMUP}" "${TF_PER_GPU}" "${seed}" \
        --set-refine "head_type=basin"
    done
  fi
done

if [[ "${DRY_RUN}" != "1" ]]; then
  "${PYTHON_BIN}" -m chemfix summarize --exp-root "${EXP_ROOT}"
  echo "== [done] Standalone Native-Scratch QM9 12-Property Main Table -> ${EXP_ROOT}/table3_qm9.md =="
fi
