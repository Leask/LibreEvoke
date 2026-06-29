#!/usr/bin/env bash
set -Eeuo pipefail

# M5c staged phase-2:
# Continue from the M5b best-recall checkpoint and add a small rank-oriented
# first-positive loss while retaining recall guardrails.

export RUN_NAME="${RUN_NAME:-ii42-qa-m5c-staged-rank-guarded-continue-q128d256-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M5c-staged-rank-guarded-continue}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_staged_rank_guarded_retrieval100_continue}"
export LINEAGE="${LINEAGE:-Qa-M5c_continue_from_M5b_step9000_rank_guarded_to_12000}"
export LOG_LABEL="${LOG_LABEL:-Qa-M5c-staged-rank-guarded-continue-q128d256}"

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M5B_DATA_ROOT="${M5B_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m5b-recall-memory-v1/data/train_weighted}"
export M5B_TRAIN_RUN="${M5B_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M5B_DATA_ROOT}}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${M5B_DATA_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/dev}"

export SESSION="${SESSION:-ii42_qa_m5c_staged_rank_guarded_continue_gpu0_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
export RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-${M5B_TRAIN_RUN}/bm25sae_stagea_step9000.pt}"
export OVERRIDE_RESUME_OPTIMIZER_LR="${OVERRIDE_RESUME_OPTIMIZER_LR:-1}"
export RESUME_SKIP_BATCHES="${RESUME_SKIP_BATCHES:-0}"

export MAX_STEPS="${MAX_STEPS:-12000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-9500,10000,10500,11000,11500,12000}"
export BATCH_SIZE="${BATCH_SIZE:-384}"
export LR="${LR:-1.0e-5}"
export RETRIEVAL_K="${RETRIEVAL_K:-100}"

export WEIGHT_COVERAGE_RECALL="${WEIGHT_COVERAGE_RECALL:-0.20}"
export WEIGHT_FIRST_POSITIVE="${WEIGHT_FIRST_POSITIVE:-0.03}"
export FIRST_POSITIVE_TEMPERATURE="${FIRST_POSITIVE_TEMPERATURE:-1.0}"
export FIRST_POSITIVE_LATE_RANK="${FIRST_POSITIVE_LATE_RANK:-20}"
export FIRST_POSITIVE_LATE_MULTIPLIER="${FIRST_POSITIVE_LATE_MULTIPLIER:-1.0}"
export WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.05}"
export COVERAGE_PAIRWISE_TEMPERATURE="${COVERAGE_PAIRWISE_TEMPERATURE:-1.0}"
export WEIGHT_COVERAGE_ADMISSION_NOHARM="${WEIGHT_COVERAGE_ADMISSION_NOHARM:-0.03}"
export COVERAGE_ADMISSION_K="${COVERAGE_ADMISSION_K:-100}"
export COVERAGE_ADMISSION_MARGIN="${COVERAGE_ADMISSION_MARGIN:-4.0}"
export COVERAGE_ADMISSION_SOURCE_RANK_K="${COVERAGE_ADMISSION_SOURCE_RANK_K:-0}"

export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-32768}"
export COVERAGE_ROW_SAMPLING="${COVERAGE_ROW_SAMPLING:-stratified}"
export COVERAGE_INDEXED_DOC_BANK="${COVERAGE_INDEXED_DOC_BANK:-1}"
export COVERAGE_ROTATE_SHARDS="${COVERAGE_ROTATE_SHARDS:-4}"
export COVERAGE_ROTATE_EVERY="${COVERAGE_ROTATE_EVERY:-2500}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export SEED="${SEED:-42625}"

exec bash "$(dirname "$0")/run_qa_m2_large_hit_oriented_smoke_gpu0_remote.sh"
