#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${RUN_ROOT}/checkpoints}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_h160_clean_soup_m311_gpu0.log}"

BASE_CHECKPOINT="${BASE_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt}"
CONT_RUN="${CONT_RUN:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6-b3000-clean-ce-b24-v1}"
CONT_STEP1500="${CONT_STEP1500:-${CONT_RUN}/bm25sae_stageb_step1500.pt}"
CONT_STEP2000="${CONT_STEP2000:-${CONT_RUN}/bm25sae_stageb_step2000.pt}"

DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
FORCE="${FORCE:-0}"

DOC_ACTIVE_K="${DOC_ACTIVE_K:-64}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-32}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
TOP_K="${TOP_K:-100}"

mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 H160 checkpoint soup + M311 start $(date -Is) ===="
echo "run_root=${RUN_ROOT}"
echo "base_checkpoint=${BASE_CHECKPOINT}"
echo "cont_step1500=${CONT_STEP1500}"
echo "cont_step2000=${CONT_STEP2000}"
echo "datasets=${DATASETS}"
echo "log_path=${LOG_PATH}"

for checkpoint in "${BASE_CHECKPOINT}" "${CONT_STEP1500}" "${CONT_STEP2000}"; do
  if [[ ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint: ${checkpoint}" >&2
    exit 1
  fi
done
if [[ ! -x "${SCRIPT_ROOT}/run_q1_mined_hard_v1_m311_smoke_gpu0.sh" ]]; then
  echo "missing M311 wrapper: ${SCRIPT_ROOT}/run_q1_mined_hard_v1_m311_smoke_gpu0.sh" >&2
  exit 1
fi
if [[ ! -s "${SCRIPT_ROOT}/scripts/research_sae_q1_checkpoint_soup.py" ]]; then
  echo "missing soup script: ${SCRIPT_ROOT}/scripts/research_sae_q1_checkpoint_soup.py" >&2
  exit 1
fi

echo "---- host GPU state ----"
nvidia-smi

echo "---- container CUDA guard ----"
docker run --rm \
  --gpus "device=0" \
  --ipc=host \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
  -w "${SCRIPT_ROOT}" \
  "${IMAGE}" \
  python3 -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))'

run_soup() {
  local output_id="$1"
  shift
  local output_checkpoint="${CHECKPOINT_DIR}/soup-${output_id}.pt"
  local summary_json="${CHECKPOINT_DIR}/soup-${output_id}-summary.json"
  local run_name="ii42-rlt-sae-q1data-h160-soup-${output_id}-m311-v1"
  local step_log="${LOG_DIR}/${run_name}.log"

  echo "==== soup ${output_id} start $(date -Is) ===="
  if [[ "${FORCE}" == "1" || ! -s "${output_checkpoint}" ]]; then
    docker run --rm \
      --network none \
      -e CUDA_VISIBLE_DEVICES= \
      -e NVIDIA_VISIBLE_DEVICES=void \
      -e PYTHONPATH="${SCRIPT_ROOT}/scripts:${REMOTE_ROOT}/diffsae-codex/src" \
      -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
      -w "${SCRIPT_ROOT}" \
      "${IMAGE}" \
      python3 scripts/research_sae_q1_checkpoint_soup.py \
        --output-id "soup-${output_id}" \
        --output-checkpoint "${output_checkpoint}" \
        --summary-json "${summary_json}" \
        "$@"
  else
    echo "reuse existing soup checkpoint: ${output_checkpoint}"
  fi

  echo "==== M311 soup ${output_id} start $(date -Is) ===="
  env \
    CHECKPOINT="${output_checkpoint}" \
    RUN_NAME="${run_name}" \
    LOG_PATH="${step_log}" \
    DATASETS="${DATASETS}" \
    DOC_ACTIVE_K="${DOC_ACTIVE_K}" \
    QUERY_ACTIVE_K="${QUERY_ACTIVE_K}" \
    MAX_DF_RATIO="${MAX_DF_RATIO}" \
    TOP_K="${TOP_K}" \
    FORCE="${FORCE}" \
    "${SCRIPT_ROOT}/run_q1_mined_hard_v1_m311_smoke_gpu0.sh"
  echo "==== M311 soup ${output_id} done $(date -Is) ===="
}

run_soup "b50-s1500w25-s2000w25" \
  --member "base_step7000:0.50:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.25:${CONT_STEP1500}" \
  --member "cont_step2000:0.25:${CONT_STEP2000}"

run_soup "b625-s1500w1875-s2000w1875" \
  --member "base_step7000:0.625:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.1875:${CONT_STEP1500}" \
  --member "cont_step2000:0.1875:${CONT_STEP2000}"

run_soup "b75-s1500w125-s2000w125" \
  --member "base_step7000:0.75:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.125:${CONT_STEP1500}" \
  --member "cont_step2000:0.125:${CONT_STEP2000}"

echo "==== Q1 H160 checkpoint soup + M311 done $(date -Is) ===="
