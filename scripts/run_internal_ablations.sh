#!/usr/bin/env bash
# Zero-Training Module-Internal Ablation Suite for ChemFix.
#
# Executes 18 strictly zero-training module-internal ablations & convergence probes on ANY
# trained ChemFix checkpoint (`best.pt`), outputting `ArmRecord`-compatible directories and
# auto-rendering Markdown/CSV/JSON ablation tables via `chemfix summarize`:
#   - Table 4A (7 rows): BasinRefineHead internal routing, mag_head, stay gate, soft-expectation, trust-region clip
#   - Table 4B (4 rows): Progressive 4-class soft-plane coverage (conj -> +spsp -> +sp2sp3 -> ring-only)
#   - Table 4C (3 rows): SO(3) topological surgery order (reverse / frozen_axis) + equal-compute K=4 R=0 ensemble
#   - Table 4D (4 rows): Closed-loop refinement round sweep R in {1, 2, 4, 5} (paired with R=0 & R=3)
#
# Environment variables:
#   CKPT               Path to trained ChemFix checkpoint (required unless DRY_RUN=1)
#   CACHE_DIR          Converted *_pairs_cache directory (default: data/qm9_pairs_cache)
#   PLANS_DIR          Converted *_pairs_plans directory (default: data/qm9_pairs_plans)
#   OUT_ROOT           Output directory for ablation arms & summary tables (default: outputs/internal_ablations)
#   DATASET_TAG        Dataset tag: qm9 | m3d | m3d_scaffold | pcq (default: qm9)
#   SPLIT_VARIANT      Split variant: default | random | scaffold (default: default)
#   EVAL_SPLIT         Primary print split: test | val (default: test; auto val if pcq)
#   DECONTAM_ONLY      1 to pass --decontaminated-eval-only (default: 0)
#   BATCH_SIZE         Evaluation batch size (default: 64)
#   NUM_WORKERS        DataLoader workers (default: 4)
#   NPROC_PER_NODE     GPUs for sharded DDP evaluation (default: 1)
#   DRY_RUN            1 to print commands without launching PyTorch (default: 0)
#   PYTHON_BIN         Python interpreter (default: python3)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

CKPT="${CKPT:-outputs/main_all_tasks/E3_goten_qm9_gap/best.pt}"
CACHE_DIR="${CACHE_DIR:-data/qm9_pairs_cache}"
PLANS_DIR="${PLANS_DIR:-data/qm9_pairs_plans}"
OUT_ROOT="${OUT_ROOT:-outputs/internal_ablations}"
DATASET_TAG="${DATASET_TAG:-qm9}"
SPLIT_VARIANT="${SPLIT_VARIANT:-default}"
if [[ "${DATASET_TAG}" == "pcq" ]]; then
  EVAL_SPLIT="${EVAL_SPLIT:-val}"
else
  EVAL_SPLIT="${EVAL_SPLIT:-test}"
fi
DECONTAM_ONLY="${DECONTAM_ONLY:-0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
DRY_RUN="${DRY_RUN:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if (( NPROC_PER_NODE > 1 )); then
  LAUNCH=( torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" -m chemfix )
else
  LAUNCH=( "${PYTHON_BIN}" -m chemfix )
fi

EXTRA_FLAGS=()
if [[ "${DECONTAM_ONLY}" == "1" ]]; then
  EXTRA_FLAGS+=( --decontaminated-eval-only )
fi

run_eval_arm() {
  local arm_id="$1"
  local role="$2"
  local notes="$3"
  shift 3
  local arm_dir="${OUT_ROOT}/${arm_id}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY-RUN] ${LAUNCH[*]} evaluate --checkpoint ${CKPT} --cache ${CACHE_DIR} --plans ${PLANS_DIR} --write-arm-dir ${arm_dir} --suite-role ${role} --suite-dataset ${DATASET_TAG} --suite-notes '${notes}' $*"
    return 0
  fi

  if [[ -f "${arm_dir}/final_metrics.json" ]]; then
    echo "== [SKIP] ${arm_id} already evaluated (${arm_dir}/final_metrics.json) =="
    return 0
  fi

  echo "== [0-Train Ablation] ${arm_id}: ${notes} =="
  "${LAUNCH[@]}" evaluate \
    --checkpoint "${CKPT}" \
    --cache "${CACHE_DIR}" \
    --plans "${PLANS_DIR}" \
    --split "${EVAL_SPLIT}" \
    --split-variant "${SPLIT_VARIANT}" \
    --input-geom rdkit \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --write-arm-dir "${arm_dir}" \
    --suite-role "${role}" \
    --suite-dataset "${DATASET_TAG}" \
    --suite-notes "${notes}" \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} \
    "$@"
}

if [[ "${DRY_RUN}" != "1" && ! -f "${CKPT}" ]]; then
  echo "[ERROR] Checkpoint not found: ${CKPT}" >&2
  echo "        Pass CKPT=outputs/.../best.pt or set DRY_RUN=1 to preview all 19 zero-training evaluations." >&2
  exit 1
fi

mkdir -p "${OUT_ROOT}"

# Reference Anchor (Full R=3 ChemFix on exact same checkpoint)
run_eval_arm "I40_full_r3_ref" "main" \
  "Full ChemFix (R=3, dual-head + stay-slot + 4-plane + BFS SO(3) surgery)" \
  --rounds 3

# --- Table 4A: BasinRefineHead Internal Routing, Offset & Stay Gate (0 Training) ---
run_eval_arm "I4A_r0_bypass" "baseline" \
  "R=0 Bypass (same checkpoint r=0 unrefined RDKit readout)" \
  --rounds 0

run_eval_arm "I4A_no_mag_offset" "ablation" \
  "w/o mag_head continuous offset (delta_c = 0, discrete basin centers only)" \
  --rounds 3 --set-refine use_mag_offset=false

run_eval_arm "I4A_lock_nearest_basin" "ablation" \
  "w/o dir_head cross-basin jump (locked to input nearest basin + mag_head only)" \
  --rounds 3 --set-refine forward_mode=lock_nearest_basin

run_eval_arm "I4A_no_stay_slot" "ablation" \
  "w/o slot-0 stay identity gate (force all planes into 1..C)" \
  --rounds 3 --set-refine use_stay_slot=false

run_eval_arm "I4A_soft_expectation" "ablation" \
  "ST-Gumbel hard routing -> Soft probability expectation (multimodal mean-collapse)" \
  --rounds 3 --set-refine forward_mode=soft_expectation

run_eval_arm "I4A_clip_30deg" "ablation" \
  "Per-round trust-region clip tightened to +-30 deg" \
  --rounds 3 --set-refine step_limit_deg=30

run_eval_arm "I4A_clip_180deg" "ablation" \
  "w/o per-round trust-region clip (+-180 deg single-jump)" \
  --rounds 3 --set-refine step_limit_deg=180

# --- Table 4B: Four-Class Soft-Plane Progressive Coverage (0 Training) ---
run_eval_arm "I4B_cov_1_conj" "ablation" \
  "Coverage: only (1) conjugated inter-plane torsions" \
  --rounds 3 --set-refine active_plane_types=1

run_eval_arm "I4B_cov_12_spsp" "ablation" \
  "Coverage: (1) conj + (2) sp3-sp3 chain torsions" \
  --rounds 3 --set-refine active_plane_types=1,2

run_eval_arm "I4B_cov_123_acyclic" "ablation" \
  "Coverage: (1)+(2)+(3) all acyclic torsions (w/o (4) ring virtual-diagonal puckering)" \
  --rounds 3 --set-refine active_plane_types=1,2,3

run_eval_arm "I4B_cov_4_ring_only" "ablation" \
  "Coverage: only (4) saturated ring virtual-diagonal puckering" \
  --rounds 3 --set-refine active_plane_types=4

# --- Table 4C: SO(3) Topological Surgery Order & Equal-Compute K=4 Ensemble (0 Training) ---
run_eval_arm "I4C_surgery_reverse" "ablation" \
  "SO(3) leaf->root reversed order (0 bond drift, breaks non-commutative composition)" \
  --rounds 3 --set-refine surgery_order=reverse

run_eval_arm "I4C_surgery_frozen_axis" "ablation" \
  "SO(3) frozen initial axes/pivots (ablates live axis update -> covalent bond tearing)" \
  --rounds 3 --set-refine surgery_order=frozen_axis

run_eval_arm "I4C_ens4_r0" "ablation" \
  "Equal-compute K=4 R=0 torsion-conformer ensemble (4x backbone forwards)" \
  --ensemble-k 4

# --- Table 4D: Refinement Round Convergence & Latency Sweep R in {1, 2, 4, 5} (0 Training) ---
for r_val in 1 2 4 5; do
  run_eval_arm "I4D_rounds_${r_val}" "hyperparam" \
    "Zero-training closed-loop round sweep R=${r_val} ($((r_val + 1))x forwards)" \
    --rounds "${r_val}"
done

if [[ "${DRY_RUN}" != "1" ]]; then
  "${PYTHON_BIN}" -m chemfix summarize \
    --exp-root "${OUT_ROOT}" \
    --out-md "${OUT_ROOT}/internal_ablations.md" \
    --out-csv "${OUT_ROOT}/internal_ablations.csv" \
    --out-json "${OUT_ROOT}/internal_ablations.json"
fi
