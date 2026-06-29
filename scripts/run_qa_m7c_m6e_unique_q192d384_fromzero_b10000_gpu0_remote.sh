#!/usr/bin/env bash
set -Eeuo pipefail

# M7c from-zero 0-10k run:
# M6e q192/d384 capacity with M6e-teacher unique recall-error replay data.

export RUN_NAME="${RUN_NAME:-ii42-qa-m7c-m6e-unique-q192d384-fromzero-b10000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M7c-M6e-unique-q192d384-fromzero-10000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q192d384_retrieval100_m6e_unique_recall_errors_fromzero}"
export LINEAGE="${LINEAGE:-Qa-M7c_M6e_teacher_unique_recall_errors_q192d384_fromzero_10000_steps}"
export LOG_LABEL="${LOG_LABEL:-Qa-M7c-M6e-unique-q192d384-fromzero-top100}"

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M5D_DATA_ROOT="${M5D_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m7c-m6e-recall-only-oversample-v1/data/train_weighted}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M5D_DATA_ROOT}}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${M5D_DATA_ROOT}}"

export SESSION="${SESSION:-ii42_qa_m7c_m6e_unique_q192d384_fromzero_gpu0_b10000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.host.sh}"

export FEATURE_K="${FEATURE_K:-192}"
export COVERAGE_QUERY_ACTIVE_K="${COVERAGE_QUERY_ACTIVE_K:-192}"
export COVERAGE_DOC_ACTIVE_K="${COVERAGE_DOC_ACTIVE_K:-384}"
export MULTIACTIVE_WIDE_QUERY_K="${MULTIACTIVE_WIDE_QUERY_K:-192}"
export MULTIACTIVE_WIDE_DOC_K="${MULTIACTIVE_WIDE_DOC_K:-384}"
export WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.05}"
export WEIGHT_COVERAGE_ADMISSION_NOHARM="${WEIGHT_COVERAGE_ADMISSION_NOHARM:-0.03}"
export COVERAGE_ADMISSION_MARGIN="${COVERAGE_ADMISSION_MARGIN:-4.0}"

exec bash "$(dirname "$0")/run_qa_m5d_dynamic_hardneg_fromzero_q128d256_b10000_gpu0_remote.sh"
