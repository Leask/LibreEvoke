#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-interp-step7000-cont-lr2e6-v1}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${RUN_ROOT}/checkpoints}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_h160_clean_interp_m311_gpu0.log}"

BASE_CHECKPOINT="${BASE_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt}"
CONT_RUN="${CONT_RUN:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6-b3000-clean-ce-b24-v1}"
TARGET_SPECS="${TARGET_SPECS:-cont_step500:${CONT_RUN}/bm25sae_stageb_step500.pt cont_step1500:${CONT_RUN}/bm25sae_stageb_step1500.pt cont_step2000:${CONT_RUN}/bm25sae_stageb_step2000.pt cont_step2500:${CONT_RUN}/bm25sae_stageb_step2500.pt}"
ALPHAS="${ALPHAS:-0.25 0.50 0.75}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
FORCE="${FORCE:-0}"

DOC_ACTIVE_K="${DOC_ACTIVE_K:-64}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-32}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
TOP_K="${TOP_K:-100}"

mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 H160 checkpoint interpolation + M311 start $(date -Is) ===="
echo "run_root=${RUN_ROOT}"
echo "base_checkpoint=${BASE_CHECKPOINT}"
echo "target_specs=${TARGET_SPECS}"
echo "alphas=${ALPHAS}"
echo "datasets=${DATASETS}"
echo "log_path=${LOG_PATH}"

if [[ ! -s "${BASE_CHECKPOINT}" ]]; then
  echo "missing base checkpoint: ${BASE_CHECKPOINT}" >&2
  exit 1
fi
if [[ ! -x "${SCRIPT_ROOT}/run_q1_mined_hard_v1_m311_smoke_gpu0.sh" ]]; then
  echo "missing M311 wrapper: ${SCRIPT_ROOT}/run_q1_mined_hard_v1_m311_smoke_gpu0.sh" >&2
  exit 1
fi
if [[ ! -s "${SCRIPT_ROOT}/scripts/research_sae_q1_checkpoint_interpolate.py" ]]; then
  echo "missing interpolation script: ${SCRIPT_ROOT}/scripts/research_sae_q1_checkpoint_interpolate.py" >&2
  exit 1
fi

for spec in ${TARGET_SPECS}; do
  target_path="${spec#*:}"
  if [[ ! -s "${target_path}" ]]; then
    echo "missing target checkpoint: ${target_path}" >&2
    exit 1
  fi
done

echo "---- host GPU state ----"
nvidia-smi

echo "---- container CUDA guard ----"
docker run --rm \
  --gpus "device=0" \
  --ipc=host \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -e PYTHONPATH="${SCRIPT_ROOT}/scripts:${REMOTE_ROOT}/diffsae-codex/src" \
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
  -w "${SCRIPT_ROOT}" \
  "${IMAGE}" \
  python3 -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))'

for spec in ${TARGET_SPECS}; do
  target_label="${spec%%:*}"
  target_path="${spec#*:}"
  echo "==== interpolate ${target_label} start $(date -Is) ===="
  docker run --rm \
    --gpus "device=0" \
    --ipc=host \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_VISIBLE_DEVICES=0 \
    -e PYTHONPATH="${SCRIPT_ROOT}/scripts:${REMOTE_ROOT}/diffsae-codex/src" \
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
    -w "${SCRIPT_ROOT}" \
    "${IMAGE}" \
    python3 scripts/research_sae_q1_checkpoint_interpolate.py \
      --base-checkpoint "${BASE_CHECKPOINT}" \
      --target-checkpoint "${target_path}" \
      --output-dir "${CHECKPOINT_DIR}" \
      --target-label "${target_label}" \
      --output-prefix interp \
      $(for alpha in ${ALPHAS}; do printf -- '--alpha %s ' "${alpha}"; done)
  echo "==== interpolate ${target_label} done $(date -Is) ===="
done

for spec in ${TARGET_SPECS}; do
  target_label="${spec%%:*}"
  for alpha in ${ALPHAS}; do
    alpha_name="${alpha/./p}"
    checkpoint="${CHECKPOINT_DIR}/interp-${target_label}-alpha$(printf '%.2f' "${alpha}").pt"
    run_name="ii42-rlt-sae-q1data-h160-interp-${target_label}-alpha${alpha_name}-m311-v1"
    step_log="${LOG_DIR}/${run_name}.log"
    if [[ ! -s "${checkpoint}" ]]; then
      echo "missing interpolated checkpoint: ${checkpoint}" >&2
      exit 1
    fi
    echo "==== M311 ${target_label} alpha=${alpha} start $(date -Is) ===="
    env \
      CHECKPOINT="${checkpoint}" \
      RUN_NAME="${run_name}" \
      LOG_PATH="${step_log}" \
      DATASETS="${DATASETS}" \
      DOC_ACTIVE_K="${DOC_ACTIVE_K}" \
      QUERY_ACTIVE_K="${QUERY_ACTIVE_K}" \
      MAX_DF_RATIO="${MAX_DF_RATIO}" \
      TOP_K="${TOP_K}" \
      FORCE="${FORCE}" \
      "${SCRIPT_ROOT}/run_q1_mined_hard_v1_m311_smoke_gpu0.sh"
    echo "==== M311 ${target_label} alpha=${alpha} done $(date -Is) ===="
  done
done

echo "==== Q1 H160 checkpoint interpolation + M311 done $(date -Is) ===="
