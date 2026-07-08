#!/usr/bin/env bash
set -Eeuo pipefail

GPU_DEVICE="${GPU_DEVICE:-0}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
LEASK_ROOT="${LEASK_ROOT:-/home/huoju/leask}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-${LEASK_ROOT}/runs/rankstage-l2-s34-s36-ood-closure-v1/s36_scoring_ablation_$(date -u +%Y%m%dT%H%M%SZ)}"

S31_HEAD="${S31_HEAD:-${LEASK_ROOT}/runs/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt}"
S32_HEAD="${S32_HEAD:-${LEASK_ROOT}/runs/rankstage-l2-s32-mixed7-full-transformer-v1/ii42-rankstage-l2-s32a-mixed7-full-lr1e4-hotpotqa-atom-transformer_20260708T013030Z/rankstage_l2_atom_transformer_best.pt}"
M6E_CKPT="${M6E_CKPT:-${LEASK_ROOT}/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

Q1_ROOT="${Q1_ROOT:-${LEASK_ROOT}/runs/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z}"
VAL_ROOT="${VAL_ROOT:-${Q1_ROOT}/validation/candidate_roots/q1_pplx_gate_dev}"
TEST_ROOT="${TEST_ROOT:-${Q1_ROOT}/test/candidate_roots/q1_pplx_gate_dev}"

mkdir -p "${RUN_ROOT}"
LOG_PATH="${RUN_ROOT}/run_s36_scoring_ablation.log"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "run_root=${RUN_ROOT}"
echo "log_path=${LOG_PATH}"
echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "gpu_device=${GPU_DEVICE}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

declare -A HEADS=(
  [s31_mixed7_balanced]="${S31_HEAD}"
  [s32_mixed7_full]="${S32_HEAD}"
)
ABLATIONS=(none rank bm25 all)

for head_label in s31_mixed7_balanced s32_mixed7_full; do
  head_ckpt="${HEADS[${head_label}]}"
  for ablation in "${ABLATIONS[@]}"; do
    out_dir="${RUN_ROOT}/${head_label}_${ablation}"
    echo "job_start=$(date -u +%Y-%m-%dT%H:%M:%SZ) head=${head_label} scalar_ablation=${ablation} out_dir=${out_dir}"
    docker run --rm \
      --gpus "device=${GPU_DEVICE}" \
      --shm-size 8g \
      --ipc=host \
      -e "CUDA_VISIBLE_DEVICES=0" \
      -e "NVIDIA_VISIBLE_DEVICES=${GPU_DEVICE}" \
      -e "PYTHONPATH=${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \
      -v "${REPO_ROOT}:${REPO_ROOT}" \
      -v "${LEASK_ROOT}:${LEASK_ROOT}" \
      -w "${REPO_ROOT}" \
      "${IMAGE}" \
      python3 scripts/analyze_rankstage_l2_atom_transformer_ood_failures.py \
        --head-checkpoint "${head_ckpt}" \
        --init-checkpoint "${M6E_CKPT}" \
        --candidate-root "${VAL_ROOT}" \
        --candidate-root "${TEST_ROOT}" \
        --output-dir "${out_dir}" \
        --run-name "s36_${head_label}_${ablation}" \
        --candidate-k 20 \
        --eval-batch-size 256 \
        --top-n 100 \
        --scalar-ablation "${ablation}" \
        --device cuda
    echo "job_done=$(date -u +%Y-%m-%dT%H:%M:%SZ) head=${head_label} scalar_ablation=${ablation}"
  done
done

summary_dir="${RUN_ROOT}/summary"
python3 "${REPO_ROOT}/scripts/summarize_rankstage_l2_ood_closure.py" \
  --input "s31_baseline=/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s31_mixed7_balanced/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --input "s32_baseline=/home/huoju/leask/runs/rankstage-l2-s33-ood-instability-analysis-v1/s32_mixed7_full/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --input "s31_none=${RUN_ROOT}/s31_mixed7_balanced_none/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --input "s31_rank=${RUN_ROOT}/s31_mixed7_balanced_rank/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --input "s31_bm25=${RUN_ROOT}/s31_mixed7_balanced_bm25/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --input "s31_all=${RUN_ROOT}/s31_mixed7_balanced_all/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --input "s32_none=${RUN_ROOT}/s32_mixed7_full_none/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --input "s32_rank=${RUN_ROOT}/s32_mixed7_full_rank/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --input "s32_bm25=${RUN_ROOT}/s32_mixed7_full_bm25/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --input "s32_all=${RUN_ROOT}/s32_mixed7_full_all/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \
  --output-dir "${summary_dir}" \
  --run-name "s36_scoring_ablation" \
  --major-family-min-rows 20

echo "summary_dir=${summary_dir}"
echo "finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
