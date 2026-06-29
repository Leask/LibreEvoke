#!/usr/bin/env bash
set -Eeuo pipefail

# M4a low-cost probe:
# - same q128/d256 capacity and M3c fixedcov objective
# - family-guarded replay train root
# - independent from-zero run, not continuation

export RUN_NAME="${RUN_NAME:-ii42-qa-m4a-familyguard-fromzero-q128d256-b10000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M4a-familyguard-fromzero-10000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_rankneutral_retrieval100_hit_familyguard_fromzero}"
export LINEAGE="${LINEAGE:-Qa-M4a_familyguard_replay_fixedcov_fromzero_q128d256_10000_steps}"
export LOG_LABEL="${LOG_LABEL:-Qa-M4a-familyguard-fromzero-top100-q128d256}"

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export FAMILYGUARD_ROOT="${FAMILYGUARD_ROOT:-${RUNS_ROOT}/ii42-qa-m4a-familyguard-replay-v1}"
export TRAIN_ROOT="${TRAIN_ROOT:-${FAMILYGUARD_ROOT}/data/train_weighted}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"

export SESSION="${SESSION:-ii42_qa_m4a_familyguard_fromzero_gpu0_b10000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
export RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

export MAX_STEPS="${MAX_STEPS:-10000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000,6500,7000,7500,8000,8500,9000,9500,10000}"
export BATCH_SIZE="${BATCH_SIZE:-384}"
export LR="${LR:-5.0e-5}"
export RETRIEVAL_K="${RETRIEVAL_K:-100}"

export WEIGHT_COVERAGE_RECALL="${WEIGHT_COVERAGE_RECALL:-0.25}"
export WEIGHT_FIRST_POSITIVE="${WEIGHT_FIRST_POSITIVE:-0.0}"
export WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.0}"
export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-32768}"
export COVERAGE_ROW_SAMPLING="${COVERAGE_ROW_SAMPLING:-stratified}"
export COVERAGE_INDEXED_DOC_BANK="${COVERAGE_INDEXED_DOC_BANK:-1}"
export COVERAGE_ROTATE_SHARDS="${COVERAGE_ROTATE_SHARDS:-4}"
export COVERAGE_ROTATE_EVERY="${COVERAGE_ROTATE_EVERY:-2500}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export SEED="${SEED:-42625}"

exec bash "$(dirname "$0")/run_qa_m2_large_hit_oriented_smoke_gpu0_remote.sh"
