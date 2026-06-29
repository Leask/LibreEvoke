#!/usr/bin/env bash
set -Eeuo pipefail

# M7a from-zero seed-repeat of the M6e q192/d384 recipe.
# Same M6a oversampled recall-memory data and M5D-like loss as M6e, but with
# a different seed to test whether the M6e gain is reproducible.

export RUN_NAME="${RUN_NAME:-ii42-qa-m7a-m6e-seed-repeat-q192d384-fromzero-b10000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M7a-M6e-seed-repeat-q192d384-fromzero-10000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q192d384_retrieval100_capacity_seed_repeat_fromzero}"
export LINEAGE="${LINEAGE:-Qa-M7a_M6e_recipe_seed_repeat_M6a_data_fromzero_10000_steps}"
export LOG_LABEL="${LOG_LABEL:-Qa-M7a-M6e-seed-repeat-q192d384-fromzero-top100}"

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M5D_DATA_ROOT="${M5D_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m6a-recall-bucket-oversample-v1/data/train_weighted}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M5D_DATA_ROOT}}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${M5D_DATA_ROOT}}"

export SESSION="${SESSION:-ii42_qa_m7a_m6e_seed_repeat_q192d384_fromzero_gpu0_b10000_v1}"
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

export SEED="${SEED:-42626}"

exec bash "$(dirname "$0")/run_qa_m5d_dynamic_hardneg_fromzero_q128d256_b10000_gpu0_remote.sh"
