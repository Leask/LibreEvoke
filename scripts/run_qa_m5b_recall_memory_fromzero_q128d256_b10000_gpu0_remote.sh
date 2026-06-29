#!/usr/bin/env bash
set -Eeuo pipefail

# M5b from-zero 0-10k run:
# M3c fixedcov objective plus recall-memory pairwise anti-forgetting replay.

export RUN_NAME="${RUN_NAME:-ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M5b-recall-memory-fromzero-10000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_rankneutral_retrieval100_hit_recall_memory_fromzero}"
export LINEAGE="${LINEAGE:-Qa-M5b_recall_memory_fixedcov_fromzero_q128d256_10000_steps}"
export LOG_LABEL="${LOG_LABEL:-Qa-M5b-recall-memory-fromzero-top100-q128d256}"

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M5B_DATA_ROOT="${M5B_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m5b-recall-memory-v1/data/train_weighted}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M5B_DATA_ROOT}}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${M5B_DATA_ROOT}}"

export SESSION="${SESSION:-ii42_qa_m5b_recall_memory_fromzero_gpu0_b10000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.host.sh}"

export MAX_STEPS="${MAX_STEPS:-10000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000,6500,7000,7500,8000,8500,9000,9500,10000}"

export WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.05}"
export COVERAGE_PAIRWISE_TEMPERATURE="${COVERAGE_PAIRWISE_TEMPERATURE:-1.0}"
export COVERAGE_BATCH_SAMPLING="${COVERAGE_BATCH_SAMPLING:-random}"

exec bash "$(dirname "$0")/run_qa_m3c_fixedcov_fromzero_q128d256_b10000_gpu0_remote.sh"
