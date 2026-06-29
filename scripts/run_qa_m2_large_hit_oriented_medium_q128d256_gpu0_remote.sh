#!/usr/bin/env bash
set -Eeuo pipefail

# QA M2 large merged hit-oriented medium probe on remote GPU0.
# Runs from zero for 2000 steps after the smoke path is validated.

export RUN_NAME="${RUN_NAME:-ii42-qa-m2-large-hit-oriented-q128d256-medium-b2000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M2-large-hit-oriented-medium}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_m2_large_hit_oriented_medium}"
export LINEAGE="${LINEAGE:-Qa-M2-large-merged-hit-oriented-from-zero-medium}"
export LOG_LABEL="${LOG_LABEL:-Qa-M2-large-hit-oriented-medium-q128d256}"

export SESSION="${SESSION:-ii42_qa_m2_large_hit_oriented_medium_gpu0_b2000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT:-/home/huoju/leask/runs}/${RUN_NAME}}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-/home/huoju/leask/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-/home/huoju/leask/logs}/${SESSION}.host.sh}"

export MAX_STEPS="${MAX_STEPS:-2000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000}"

export BATCH_SIZE="${BATCH_SIZE:-384}"
export LR="${LR:-1.0e-4}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-8192}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export SEED="${SEED:-42625}"

exec bash "$(dirname "$0")/run_qa_m2_large_hit_oriented_smoke_gpu0_remote.sh"
