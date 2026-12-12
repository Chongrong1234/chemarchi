#!/usr/bin/env bash
# Main Table II: Molecule3D Full Mainstream Method Benchmark on RDKit Conformers (GotenNet Table 2 Style).
#
# Evaluates the complete 2017-2026 mainstream molecular model spectrum + our closed-loop
# `ChemFix (R=3)` strictly on RDKit 16-choose-1 MMFF conformers (`data/m3d_pairs_cache`),
# following GotenNet (ICLR 2025) Table 2's exact 5-column evaluation protocol per model:
#   - Random Split (6:2:2)   : `mu` (D), `homo` (eV), `lumo` (eV), `gap` (eV) -> `std.` auto-computed
#   - Scaffold Split (6:2:2) : `gap` (eV)  [set FULL_SCAFFOLD_4TASKS=1 to run all 4 on Scaffold too]
#
# Supported method tokens in `MODELS`:
#   - Tier A (2D / 2D->3D): `gtmgc_ckpt`, `gin_vn`
#   - Tier B (Pretrained 3D Foundation Ckpts): `unimol2_ft`, `unimol_ft`
#   - Tier C (3D Invariant / Equivariant RDKit Baselines):
#       `schnet`, `dimenetpp`, `comenet`, `spherenet`, `painn`, `et`, `leftnet`,
#       `tensornet`, `visnet`, `goten_r0` (+ 0-train `goten_ens4`), `demol_r0`
#   - Tier D (Our Dual Conformation Refinement Frameworks):
#       `chemfix_gnn` (Graph-Network Conformation Refinement Framework, alias: `goten_chemfix`),
#       `chemfix_transformer` (Transformer Conformation Refinement Framework, alias: `demol_chemfix`)
#
# Environment variables:
#   EXP_ROOT              Output experiment root (default: outputs/main_all_tasks)
#   DATA_ROOT             Data root containing m3d_pairs_cache & m3d_pairs_plans (default: data)
#   MODEL_TIER            core (recommended high-ROI set, default) | full (all 17 methods) | ours_only
#   MODELS                Explicit comma-separated override of method tokens (overrides MODEL_TIER)
#   TASKS_FILTER          Optional comma-separated target filter (e.g. gap or mu,homo,lumo,gap)
#   FULL_SCAFFOLD_4TASKS  1 to also run mu,homo,lumo on Scaffold split (default: 0 = GotenNet Table 2 gap-only Scaffold)
#   BUDGET_PROFILE        paper (300k steps, default) | stage_a (100k steps)
#   SEEDS                 Comma-separated seeds (default: 42)
#   NPROC_PER_NODE        GPUs per node for torchrun DDP (default: auto-detected or 1)
#   PER_GPU_BATCH         Per-GPU micro-batch (default: 32; global batch locked to 1024)
#   NUM_WORKERS           DataLoader workers per rank (default: 4)
#   STRICT_DEPS           1 to fail instead of skipping optional uninstalled external packages (default: 0)
#   LIST_ONLY             1 to print the GotenNet-Table-2 Molecule3D manifest and exit (default: 0)
#   DRY_RUN               1 to verify all configs via --dry-run (default: 0)
#   PYTHON_BIN            Python interpreter (default: python3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

EXP_ROOT="${EXP_ROOT:-outputs/main_all_tasks}"
DATA_ROOT="${DATA_ROOT:-data}"
MODEL_TIER="${MODEL_TIER:-full}"
MODELS="${MODELS:-}"
TASKS_FILTER="${TASKS_FILTER:-}"
FULL_SCAFFOLD_4TASKS="${FULL_SCAFFOLD_4TASKS:-0}"
BUDGET_PROFILE="${BUDGET_PROFILE:-paper}"
SEEDS="${SEEDS:-42}"
PER_GPU_BATCH="${PER_GPU_BATCH:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
STRICT_DEPS="${STRICT_DEPS:-0}"
LIST_ONLY="${LIST_ONLY:-0}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${LIST_ONLY}" == "1" ]]; then
  "${PYTHON_BIN}" -m chemfix manifest \
    --suite-mode m3d_rdkit_main \
    --budget-profile "${BUDGET_PROFILE}" \
    --seeds "${SEEDS}" \
    --exp-root "${EXP_ROOT}"
  exit 0
fi

if [[ -z "${MODELS}" ]]; then
  case "${MODEL_TIER}" in
    core)
      MODELS="gtmgc_ckpt,gin_vn,unimol2_ft,schnet,painn,et,tensornet,visnet,goten_r0,goten_ens4,demol_r0,chemfix_gnn,chemfix_transformer"
      ;;
    full)
      MODELS="gtmgc_ckpt,gin_vn,unimol_ft,unimol2_ft,schnet,dimenetpp,spherenet,comenet,painn,et,leftnet,tensornet,visnet,goten_r0,goten_ens4,demol_r0,chemfix_gnn,chemfix_transformer"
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

if [[ -z "${NPROC_PER_NODE:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NPROC_PER_NODE="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
    [[ "${NPROC_PER_NODE}" -lt 1 ]] && NPROC_PER_NODE=1
  else
    NPROC_PER_NODE=1
  fi
fi

GLOBAL_BATCH=1024
DENOM=$(( NPROC_PER_NODE * PER_GPU_BATCH ))
ACCUM_1024=$(( (GLOBAL_BATCH + DENOM - 1) / DENOM ))
(( ACCUM_1024 < 1 )) && ACCUM_1024=1

if [[ "${BUDGET_PROFILE}" == "paper" ]]; then
  M3D_STEPS=300000
  M3D_WARMUP=10000
  UNIMOL_EPOCHS=5
else
  M3D_STEPS=100000
  M3D_WARMUP=10000
  UNIMOL_EPOCHS=2
fi

if [[ "${DRY_RUN}" == "1" ]] || (( NPROC_PER_NODE <= 1 )); then
  LAUNCH=( "${PYTHON_BIN}" -m chemfix )
else
  LAUNCH=( torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" -m chemfix )
fi

CACHE_DIR="${DATA_ROOT}/m3d_pairs_cache"
PLANS_DIR="${DATA_ROOT}/m3d_pairs_plans"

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

run_external_track_col() {
  local track="$1"
  local ds_tag="$2"
  local split_var="$3"
  local tgt="$4"
  local seed="$5"

  task_enabled "${tgt}" || return 0
  check_track_dep "${track}" || return 0

  local arm_id
  arm_id="$(arm_id_for "E0_${track}_${ds_tag}_${tgt}" "${seed}")"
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

  echo "== [M3D RDKit Baseline | ${track} | ${ds_tag} | target=${tgt}] -> ${out_dir} =="
  "${LAUNCH[@]}" train \
    --track "${track}" \
    --preset base \
    --cache "${CACHE_DIR}" \
    --plans "${PLANS_DIR}" \
    --target "${tgt}" \
    --split-variant "${split_var}" \
    --input-geom rdkit \
    --out-dir "${out_dir}" \
    --suite-role vanilla_baseline \
    --suite-dataset "${ds_tag}" \
    --set-train "total_steps=${M3D_STEPS}" \
    --set-train "warmup_steps=${M3D_WARMUP}" \
    --set-train "batch_size=${PER_GPU_BATCH}" \
    --set-train "accum_steps=${ACCUM_1024}" \
    --set-train "num_workers=${NUM_WORKERS}" \
    --set-train "lr_schedule=cosine" \
    --set-train "lr=3e-4" \
    --set-train "seed=${seed}" \
    ${extra_flags[@]+"${extra_flags[@]}"}

  if [[ "${DRY_RUN}" != "1" ]]; then
    "${PYTHON_BIN}" -m chemfix summarize --exp-root "${EXP_ROOT}" >/dev/null || true
  fi
}

run_native_backbone_col() {
  local arm_base="$1"
  local track="$2"
  local cfg_rel="$3"
  local role="$4"
  local rounds="$5"
  local ds_tag="$6"
  local split_var="$7"
  local tgt="$8"
  local seed="$9"
  shift 9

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
  if (( rounds == 0 )); then
    enabled_str="false"
  fi

  echo "== [M3D ${role} R=${rounds} | ${track} | ${ds_tag} | target=${tgt}] -> ${out_dir} =="
  "${LAUNCH[@]}" train \
    --track "${track}" \
    --config "${REPO_ROOT}/${cfg_rel}" \
    --cache "${CACHE_DIR}" \
    --plans "${PLANS_DIR}" \
    --target "${tgt}" \
    --split-variant "${split_var}" \
    --input-geom rdkit \
    --out-dir "${out_dir}" \
    --suite-role "${role}" \
    --suite-dataset "${ds_tag}" \
    --set-train "total_steps=${M3D_STEPS}" \
    --set-train "warmup_steps=${M3D_WARMUP}" \
    --set-train "batch_size=${PER_GPU_BATCH}" \
    --set-train "accum_steps=${ACCUM_1024}" \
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

# Build GotenNet Table 2 (ds_tag, split_variant, target) column list
COLS=(
  "m3d:random:mu"
  "m3d:random:homo"
  "m3d:random:lumo"
  "m3d:random:gap"
  "m3d_scaffold:scaffold:gap"
)
if [[ "${FULL_SCAFFOLD_4TASKS}" == "1" ]]; then
  COLS+=(
    "m3d_scaffold:scaffold:mu"
    "m3d_scaffold:scaffold:homo"
    "m3d_scaffold:scaffold:lumo"
  )
fi

IFS=',' read -r -a SEED_ARRAY <<< "${SEEDS}"
for raw_seed in "${SEED_ARRAY[@]}"; do
  seed="$(echo "${raw_seed}" | tr -d '[:space:]')"
  [[ -z "${seed}" ]] && continue

  # 1. Tier A: Official HF GTMGC 0-train gap checkpoint + Native 2D GIN-Virtual
  if model_enabled "gtmgc_ckpt" && task_enabled "gap"; then
    GTMGC_ID="$(arm_id_for "CKPT_gtmgc_m3d_gap" "${seed}")"
    if [[ "${DRY_RUN}" == "1" ]]; then
      "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_opensource_ckpts.py" \
        --backend gtmgc_hf \
        --hf-repo RichXuOvO/GTMGC_Large-Molecule3D-Random-Gap \
        --cache "${CACHE_DIR}" --plans "${PLANS_DIR}" \
        --split test --split-variant random \
        --suite-dataset m3d --write-arm-dir "${EXP_ROOT}/${GTMGC_ID}" --dry-run
    elif "${PYTHON_BIN}" -c "import transformers, torch" 2>/dev/null; then
      [[ -f "${EXP_ROOT}/${GTMGC_ID}/final_metrics.json" ]] || \
      "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_opensource_ckpts.py" \
        --backend gtmgc_hf \
        --hf-repo RichXuOvO/GTMGC_Large-Molecule3D-Random-Gap \
        --cache "${CACHE_DIR}" --plans "${PLANS_DIR}" \
        --split test --split-variant random \
        --suite-dataset m3d --write-arm-dir "${EXP_ROOT}/${GTMGC_ID}" || true
    else
      echo "== [SKIP-DEP] transformers not installed for gtmgc_ckpt =="
    fi
  fi

  # 2. Tier B: Official Pretrained 3D Foundation Checkpoints (Uni-Mol v1 & Uni-Mol2 across all 5 cols)
  for u_tok in unimol_ft unimol2_ft; do
    if model_enabled "${u_tok}"; then
      u_arch="unimolv1"
      u_tag="unimol"
      [[ "${u_tok}" == "unimol2_ft" ]] && { u_arch="unimolv2"; u_tag="unimol2"; }
      for col_spec in "${COLS[@]}"; do
        IFS=':' read -r ds_t sp_v tgt <<< "${col_spec}"
        task_enabled "${tgt}" || continue
        UID_ARM="$(arm_id_for "FT_${u_tag}_${ds_t}_${tgt}" "${seed}")"
        if [[ "${DRY_RUN}" == "1" ]]; then
          "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_opensource_ckpts.py" \
            --backend unimol_tools --unimol-arch "${u_arch}" --unimol-size 84m \
            --finetune-epochs "${UNIMOL_EPOCHS}" --target "${tgt}" \
            --cache "${CACHE_DIR}" --plans "${PLANS_DIR}" \
            --split test --split-variant "${sp_v}" \
            --suite-dataset "${ds_t}" --write-arm-dir "${EXP_ROOT}/${UID_ARM}" --dry-run
        elif "${PYTHON_BIN}" -c "import unimol_tools" 2>/dev/null; then
          [[ -f "${EXP_ROOT}/${UID_ARM}/final_metrics.json" ]] || \
          "${PYTHON_BIN}" "${REPO_ROOT}/scripts/eval_opensource_ckpts.py" \
            --backend unimol_tools --unimol-arch "${u_arch}" --unimol-size 84m \
            --finetune-epochs "${UNIMOL_EPOCHS}" --target "${tgt}" \
            --cache "${CACHE_DIR}" --plans "${PLANS_DIR}" \
            --split test --split-variant "${sp_v}" \
            --suite-dataset "${ds_t}" --write-arm-dir "${EXP_ROOT}/${UID_ARM}"
        else
          echo "== [SKIP-DEP] unimol_tools not installed for ${u_tok} =="
        fi
      done
    fi
  done

  # 3. Tier A/C External 2D & 3D Mainstream Tracks across all GotenNet Table 2 columns
  for ext_tr in gin_vn schnet dimenetpp spherenet comenet painn et leftnet tensornet visnet; do
    if model_enabled "${ext_tr}"; then
      for col_spec in "${COLS[@]}"; do
        IFS=':' read -r ds_t sp_v tgt <<< "${col_spec}"
        run_external_track_col "${ext_tr}" "${ds_t}" "${sp_v}" "${tgt}" "${seed}"
      done
    fi
  done

  # 4. Tier C Native Unmodified GotenNet (R=0) + 0-Train K=4 Ensemble + Unmodified DeMol (R=0)
  if model_enabled "goten_r0"; then
    for col_spec in "${COLS[@]}"; do
      IFS=':' read -r ds_t sp_v tgt <<< "${col_spec}"
      run_native_backbone_col \
        "E0_vanilla_goten_${ds_t}_${tgt}" "goten" "configs/chemfix_gnn_m3d.json" \
        "vanilla_baseline" 0 "${ds_t}" "${sp_v}" "${tgt}" "${seed}" \
        --set-model "use_atom_ic_feats=false" --set-model "use_equivariant_readout=false" \
        --set-loss "geom_w_start=0.0" --set-loss "geom_w_end=0.0" \
        --set-loss "w_clash=0.0" --set-loss "r0_calib_w=0.0"
    done
  fi

  if model_enabled "goten_ens4" && [[ "${DRY_RUN}" != "1" ]]; then
    for col_spec in "${COLS[@]}"; do
      IFS=':' read -r ds_t sp_v tgt <<< "${col_spec}"
      task_enabled "${tgt}" || continue
      SRC_CKPT="${EXP_ROOT}/$(arm_id_for "E0_vanilla_goten_${ds_t}_${tgt}" "${seed}")/best.pt"
      ENS_DIR="${EXP_ROOT}/$(arm_id_for "E0ens4_goten_${ds_t}_${tgt}" "${seed}")"
      if [[ -f "${SRC_CKPT}" && ! -f "${ENS_DIR}/final_metrics.json" ]]; then
        "${LAUNCH[@]}" evaluate \
          --checkpoint "${SRC_CKPT}" \
          --cache "${CACHE_DIR}" --plans "${PLANS_DIR}" \
          --target "${tgt}" --split test --split-variant "${sp_v}" \
          --input-geom rdkit --ensemble-k 4 \
          --write-arm-dir "${ENS_DIR}" \
          --suite-role baseline_ens --suite-dataset "${ds_t}"
      fi
    done
  fi

  if model_enabled "demol_r0"; then
    for col_spec in "${COLS[@]}"; do
      IFS=':' read -r ds_t sp_v tgt <<< "${col_spec}"
      run_native_backbone_col \
        "E0_vanilla_demol_${ds_t}_${tgt}" "demol" "configs/chemfix_transformer_m3d.json" \
        "vanilla_baseline" 0 "${ds_t}" "${sp_v}" "${tgt}" "${seed}" \
        --set-model "tors_dual_channel=false" --set-model "bond_ic_feats=false" \
        --set-model "use_bond_repr_in_head=false" \
        --set-loss "geom_w_start=0.0" --set-loss "geom_w_end=0.0" \
        --set-loss "w_clash=0.0" --set-loss "r0_calib_w=0.0"
    done
  fi

  # 5. Tier D: Our Dual Conformation Refinement Frameworks (ChemFix-GNN & ChemFix-Transformer)
  if model_enabled "chemfix_gnn" || model_enabled "goten_chemfix"; then
    for col_spec in "${COLS[@]}"; do
      IFS=':' read -r ds_t sp_v tgt <<< "${col_spec}"
      run_native_backbone_col \
        "E3_chemfix_gnn_${ds_t}_${tgt}" "chemfix_gnn" "configs/chemfix_gnn_m3d.json" \
        "main" 3 "${ds_t}" "${sp_v}" "${tgt}" "${seed}" \
        --set-refine "head_type=basin"
    done
  fi

  if model_enabled "chemfix_transformer" || model_enabled "demol_chemfix"; then
    for col_spec in "${COLS[@]}"; do
      IFS=':' read -r ds_t sp_v tgt <<< "${col_spec}"
      run_native_backbone_col \
        "E1_chemfix_tf_${ds_t}_${tgt}" "chemfix_transformer" "configs/chemfix_transformer_m3d.json" \
        "main" 3 "${ds_t}" "${sp_v}" "${tgt}" "${seed}" \
        --set-refine "head_type=basin"
    done
  fi
done

if [[ "${DRY_RUN}" != "1" ]]; then
  "${PYTHON_BIN}" -m chemfix summarize --exp-root "${EXP_ROOT}"
  echo "== [done] Standalone GotenNet-style Molecule3D Main Table -> ${EXP_ROOT}/table2_molecule3d.md =="
fi
