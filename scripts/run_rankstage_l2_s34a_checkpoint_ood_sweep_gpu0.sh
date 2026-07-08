#!/usr/bin/env bash
set -Eeuo pipefail

GPU_DEVICE="${GPU_DEVICE:-0}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/s34a_checkpoint_sweep_validation_$(date -u +%Y%m%dT%H%M%SZ)}"

S31_HEAD="${S31_HEAD:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt}"
S34A_ROOT="${S34A_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-bm25free-balanced-full-v1/ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z}"
M6E_CKPT="${M6E_CKPT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
VALIDATION_ROOT="${VALIDATION_ROOT:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z/validation/candidate_roots/q1_pplx_gate_dev}"

mkdir -p "${RUN_ROOT}"
LOG_PATH="${RUN_ROOT}/run_s34a_checkpoint_sweep_validation.log"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "run_root=${RUN_ROOT}"
echo "log_path=${LOG_PATH}"
echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "gpu_device=${GPU_DEVICE}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

JOBS=(
  "s31_baseline|${S31_HEAD}|none"
  "s31_zero_bm25_scoring|${S31_HEAD}|bm25"
  "s34a_best|${S34A_ROOT}/rankstage_l2_atom_transformer_best.pt|bm25"
  "s34a_step500|${S34A_ROOT}/rankstage_l2_atom_transformer_step500.pt|bm25"
  "s34a_step1000|${S34A_ROOT}/rankstage_l2_atom_transformer_step1000.pt|bm25"
  "s34a_step1500|${S34A_ROOT}/rankstage_l2_atom_transformer_step1500.pt|bm25"
  "s34a_step2000|${S34A_ROOT}/rankstage_l2_atom_transformer_step2000.pt|bm25"
  "s34a_step3000|${S34A_ROOT}/rankstage_l2_atom_transformer_step3000.pt|bm25"
  "s34a_step4000|${S34A_ROOT}/rankstage_l2_atom_transformer_step4000.pt|bm25"
  "s34a_step5000|${S34A_ROOT}/rankstage_l2_atom_transformer_step5000.pt|bm25"
  "s34a_step6000|${S34A_ROOT}/rankstage_l2_atom_transformer_step6000.pt|bm25"
)

summary_args=()
for spec in "${JOBS[@]}"; do
  IFS='|' read -r label checkpoint scalar_ablation <<<"${spec}"
  out_dir="${RUN_ROOT}/${label}"
  if [[ ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint: ${checkpoint}" >&2
    exit 2
  fi
  echo "job_start=$(date -u +%Y-%m-%dT%H:%M:%SZ) label=${label} scalar_ablation=${scalar_ablation}"
  docker run --rm \
    --gpus "device=${GPU_DEVICE}" \
    --shm-size 8g \
    --ipc=host \
    -e "CUDA_VISIBLE_DEVICES=0" \
    -e "NVIDIA_VISIBLE_DEVICES=${GPU_DEVICE}" \
    -e "PYTHONPATH=${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \
    -v "${REPO_ROOT}:${REPO_ROOT}" \
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
    -w "${REPO_ROOT}" \
    "${IMAGE}" \
    python3 scripts/analyze_rankstage_l2_atom_transformer_ood_failures.py \
      --head-checkpoint "${checkpoint}" \
      --init-checkpoint "${M6E_CKPT}" \
      --candidate-root "${VALIDATION_ROOT}" \
      --output-dir "${out_dir}" \
      --run-name "s34a_checkpoint_sweep_validation_${label}" \
      --candidate-k 20 \
      --eval-batch-size 256 \
      --top-n 100 \
      --scalar-ablation "${scalar_ablation}" \
      --device cuda
  summary_args+=(--input "${label}=${out_dir}/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl")
  echo "job_done=$(date -u +%Y-%m-%dT%H:%M:%SZ) label=${label}"
done

python3 "${REPO_ROOT}/scripts/summarize_rankstage_l2_ood_closure.py" \
  "${summary_args[@]}" \
  --output-dir "${RUN_ROOT}/summary" \
  --run-name "s34a_checkpoint_sweep_validation" \
  --major-family-min-rows 20

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
