#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_data_next_two_gpu0.log}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1-DATA next two directions start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "log_path=${LOG_PATH}"
echo "script_root=${SCRIPT_ROOT}"
echo "GPU policy: docker and wrappers must expose GPU0 only"

bash "${SCRIPT_ROOT}/run_q1_data_next_fp_quality_gpu0.sh"
bash "${SCRIPT_ROOT}/run_q1_data_next_trec_graded_gpu0.sh"

echo "==== Q1-DATA next two directions done $(date -Is) ===="
