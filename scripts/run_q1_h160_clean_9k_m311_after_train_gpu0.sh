#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"

TRAIN_SESSION="${TRAIN_SESSION:-q1_h160_clean_old_init_b9000_b24_gpu0}"
CHECKPOINT_RUN="${CHECKPOINT_RUN:-ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${RUNS_ROOT}/${CHECKPOINT_RUN}}"
RUN_NAME_PREFIX="${RUN_NAME_PREFIX:-ii42-rlt-sae-q1data-h160-clean-b24}"
STEPS="${STEPS:-500 1000 1500 2000 3000 4000 5000 6000 7000 8000 9000}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
FORCE="${FORCE:-0}"
SLEEP_SECONDS="${SLEEP_SECONDS:-300}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_h160_clean_b9000_b24_m311_after_train_gpu0.log}"
M311_WRAPPER="${M311_WRAPPER:-${SCRIPT_ROOT}/run_q1_mined_hard_v1_m311_smoke_gpu0.sh}"

DOC_ACTIVE_K="${DOC_ACTIVE_K:-64}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-32}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
TOP_K="${TOP_K:-100}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 H160 clean 9k M311 after-train controller start $(date -Is) ===="
echo "train_session=${TRAIN_SESSION}"
echo "checkpoint_dir=${CHECKPOINT_DIR}"
echo "run_name_prefix=${RUN_NAME_PREFIX}"
echo "steps=${STEPS}"
echo "datasets=${DATASETS}"
echo "m311_wrapper=${M311_WRAPPER}"
echo "log_path=${LOG_PATH}"

if [[ ! -x "${M311_WRAPPER}" ]]; then
  echo "missing executable M311 wrapper: ${M311_WRAPPER}" >&2
  exit 1
fi

while tmux has-session -t "${TRAIN_SESSION}" >/dev/null 2>&1; do
  echo "==== waiting for ${TRAIN_SESSION} $(date -Is) ===="
  sleep "${SLEEP_SECONDS}"
done

SUMMARY="${CHECKPOINT_DIR}/bm25sae_stageb_summary.json"
if [[ ! -s "${SUMMARY}" ]]; then
  echo "training session ended but summary is missing: ${SUMMARY}" >&2
  exit 1
fi

run_m311() {
  local label="$1"
  local checkpoint="$2"
  local run_name="${RUN_NAME_PREFIX}-${label}-m311-v1"
  local step_log="${LOG_DIR}/${run_name}.log"

  if [[ ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint for ${label}: ${checkpoint}" >&2
    exit 1
  fi

  echo "==== M311 ${label} start $(date -Is) ===="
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
    "${M311_WRAPPER}"
  echo "==== M311 ${label} done $(date -Is) ===="
}

for step in ${STEPS}; do
  run_m311 "step${step}" "${CHECKPOINT_DIR}/bm25sae_stageb_step${step}.pt"
done

run_m311 "best" "${CHECKPOINT_DIR}/bm25sae_stageb_best.pt"

echo "==== Q1 H160 clean 9k M311 after-train controller done $(date -Is) ===="
