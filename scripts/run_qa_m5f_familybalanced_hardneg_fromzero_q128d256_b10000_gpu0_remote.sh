#!/usr/bin/env bash
set -Eeuo pipefail

# M5f from-zero 0-10k run:
# same objective as M5d, but using family-capped mined rows.

export RUN_NAME="${RUN_NAME:-ii42-qa-m5f-familybalanced-hardneg-fromzero-q128d256-b10000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M5f-familybalanced-hardneg-fromzero-10000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_rankneutral_retrieval100_hit_familybalanced_hardneg_fromzero}"
export LINEAGE="${LINEAGE:-Qa-M5f_familybalanced_dynamic_hardneg_fromzero_q128d256_10000_steps}"
export LOG_LABEL="${LOG_LABEL:-Qa-M5f-familybalanced-hardneg-fromzero-top100-q128d256}"

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M5D_DATA_ROOT="${M5D_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m5f-familybalanced-hardneg-v1/data/train_weighted}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M5D_DATA_ROOT}}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${M5D_DATA_ROOT}}"

export SESSION="${SESSION:-ii42_qa_m5f_familybalanced_hardneg_fromzero_gpu0_b10000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.host.sh}"

exec bash "$(dirname "$0")/run_qa_m5d_dynamic_hardneg_fromzero_q128d256_b10000_gpu0_remote.sh"
