#!/usr/bin/env bash
set -Eeuo pipefail

# QA M2 large merged hit-oriented smoke on remote GPU0.
# Data must first be built by run_qa_m2_large_hit_oriented_build_remote.sh.

export RUN_NAME="${RUN_NAME:-ii42-qa-m2-large-hit-oriented-q128d256-smoke-b500-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M2-large-hit-oriented-smoke}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_m2_large_hit_oriented_smoke}"
export LINEAGE="${LINEAGE:-Qa-M2-large-merged-hit-oriented-from-zero}"
export LOG_LABEL="${LOG_LABEL:-Qa-M2-large-hit-oriented-smoke-q128d256}"

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export QA_ROOT="${QA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1}"
export QA_MANIFEST="${QA_MANIFEST:-${QA_ROOT}/manifests/qa0_manifest_index_v2.json}"
export M2_DATA_ROOT="${M2_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M2_DATA_ROOT}/data/m2_large/train}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${M2_DATA_ROOT}/data/m2_large/dev}"

export SESSION="${SESSION:-ii42_qa_m2_large_hit_oriented_smoke_gpu0_b500_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

export MAX_STEPS="${MAX_STEPS:-500}"
export EVAL_EVERY="${EVAL_EVERY:-100}"
export SAVE_EVERY="${SAVE_EVERY:-100}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-100,200,500}"
export BATCH_SIZE="${BATCH_SIZE:-384}"
export LR="${LR:-1.0e-4}"

export COVERAGE_QUERY_ACTIVE_K="${COVERAGE_QUERY_ACTIVE_K:-128}"
export COVERAGE_DOC_ACTIVE_K="${COVERAGE_DOC_ACTIVE_K:-256}"
export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-8192}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export CANDIDATE_EVAL_BATCH_SIZE="${CANDIDATE_EVAL_BATCH_SIZE:-64}"

export WEIGHT_COVERAGE_RECALL="${WEIGHT_COVERAGE_RECALL:-0.5}"
export WEIGHT_FIRST_POSITIVE="${WEIGHT_FIRST_POSITIVE:-0.25}"
export WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.05}"
export WEIGHT_COVERAGE_COMPLEMENT_CE="${WEIGHT_COVERAGE_COMPLEMENT_CE:-0.0}"
export WEIGHT_COVERAGE_DENSE_KL="${WEIGHT_COVERAGE_DENSE_KL:-0.0}"
export FIRST_POSITIVE_LATE_RANK="${FIRST_POSITIVE_LATE_RANK:-20}"
export FIRST_POSITIVE_LATE_MULTIPLIER="${FIRST_POSITIVE_LATE_MULTIPLIER:-1.0}"
export SEED="${SEED:-42625}"

exec bash "$(dirname "$0")/run_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_remote.sh"
