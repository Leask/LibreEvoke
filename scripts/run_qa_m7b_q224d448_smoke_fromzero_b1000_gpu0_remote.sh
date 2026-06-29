#!/usr/bin/env bash
set -Eeuo pipefail

# M7b q224/d448 capacity smoke.
# Same M6a oversampled recall-memory data and M5D-like loss as M6e/M7a.
# This is intentionally limited to 1,000 from-zero steps; do not use it as a
# full-run substitute.

export RUN_NAME="${RUN_NAME:-ii42-qa-m7b-q224d448-smoke-fromzero-b1000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M7b-q224d448-smoke-fromzero-1000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q224d448_retrieval100_capacity_smoke_fromzero}"
export LINEAGE="${LINEAGE:-Qa-M7b_capacity_q224d448_M6a_data_fromzero_1000_step_smoke}"
export LOG_LABEL="${LOG_LABEL:-Qa-M7b-q224d448-smoke-fromzero-top100}"

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M5D_DATA_ROOT="${M5D_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m6a-recall-bucket-oversample-v1/data/train_weighted}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M5D_DATA_ROOT}}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${M5D_DATA_ROOT}}"

export SESSION="${SESSION:-ii42_qa_m7b_q224d448_smoke_fromzero_gpu0_b1000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.host.sh}"

export FEATURE_K="${FEATURE_K:-224}"
export COVERAGE_QUERY_ACTIVE_K="${COVERAGE_QUERY_ACTIVE_K:-224}"
export COVERAGE_DOC_ACTIVE_K="${COVERAGE_DOC_ACTIVE_K:-448}"
export MULTIACTIVE_WIDE_QUERY_K="${MULTIACTIVE_WIDE_QUERY_K:-224}"
export MULTIACTIVE_WIDE_DOC_K="${MULTIACTIVE_WIDE_DOC_K:-448}"

export MAX_STEPS="${MAX_STEPS:-1000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000}"

export WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.05}"
export WEIGHT_COVERAGE_ADMISSION_NOHARM="${WEIGHT_COVERAGE_ADMISSION_NOHARM:-0.03}"
export COVERAGE_ADMISSION_MARGIN="${COVERAGE_ADMISSION_MARGIN:-4.0}"

# Keep the M6e seed so this isolates capacity as much as possible.
export SEED="${SEED:-42625}"

exec bash "$(dirname "$0")/run_qa_m5d_dynamic_hardneg_fromzero_q128d256_b10000_gpu0_remote.sh"
