#!/usr/bin/env bash
set -Eeuo pipefail

# M3c from-zero 0-10k run with fixed coverage loading:
# - indexed coverage doc bank
# - stratified coverage row sampling
# - rotating disjoint coverage shards
#
# This is an independent run, not a continuation from any checkpoint.

export RUN_NAME="${RUN_NAME:-ii42-qa-m3c-fixedcov-fromzero-q128d256-b10000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M3c-fixedcov-fromzero-10000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_rankneutral_retrieval100_hit_fixedcov_fromzero}"
export LINEAGE="${LINEAGE:-Qa-M3c_fixedcov_fromzero_m2a_weighted_top100_hit_rankneutral_10000_steps}"
export LOG_LABEL="${LOG_LABEL:-Qa-M3c-fixedcov-fromzero-top100-q128d256}"

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M2A_DATA_ROOT="${M2A_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m2a-noharm-repair-v1}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M2A_DATA_ROOT}/data/m2a_noharm_repair/train_weighted}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/dev}"

export SESSION="${SESSION:-ii42_qa_m3c_fixedcov_fromzero_gpu0_b10000_v1}"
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
