#!/usr/bin/env bash
set -Eeuo pipefail

# QA M2a no-harm repair probe on remote GPU0.
# Uses the M2 large data with conservative old/new row_weight repair and lower
# hit-oriented pressure. This is a 1000-step probe, not full training.

export RUN_NAME="${RUN_NAME:-ii42-qa-m2a-noharm-repair-q128d256-b1000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M2a-noharm-repair-probe}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_m2a_noharm_repair}"
export LINEAGE="${LINEAGE:-Qa-M2a_weighted_old_replay_plus_conservative_hit-oriented_from-zero_probe}"
export LOG_LABEL="${LOG_LABEL:-Qa-M2a-noharm-repair-q128d256}"

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export QA_ROOT="${QA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1}"
export QA_MANIFEST="${QA_MANIFEST:-${QA_ROOT}/manifests/qa0_manifest_index_v2.json}"
export M2_DATA_ROOT="${M2_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1}"
export M2A_DATA_ROOT="${M2A_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m2a-noharm-repair-v1}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M2A_DATA_ROOT}/data/m2a_noharm_repair/train_weighted}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${M2_DATA_ROOT}/data/m2_large/dev}"

export SESSION="${SESSION:-ii42_qa_m2a_noharm_repair_gpu0_b1000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

export MAX_STEPS="${MAX_STEPS:-1000}"
export EVAL_EVERY="${EVAL_EVERY:-250}"
export SAVE_EVERY="${SAVE_EVERY:-250}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500,750,1000}"

export BATCH_SIZE="${BATCH_SIZE:-384}"
export LR="${LR:-5.0e-5}"
export COVERAGE_QUERY_ACTIVE_K="${COVERAGE_QUERY_ACTIVE_K:-128}"
export COVERAGE_DOC_ACTIVE_K="${COVERAGE_DOC_ACTIVE_K:-256}"
export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-8192}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export CANDIDATE_EVAL_BATCH_SIZE="${CANDIDATE_EVAL_BATCH_SIZE:-64}"

export WEIGHT_COVERAGE_RECALL="${WEIGHT_COVERAGE_RECALL:-0.20}"
export WEIGHT_FIRST_POSITIVE="${WEIGHT_FIRST_POSITIVE:-0.25}"
export WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.0}"
export WEIGHT_COVERAGE_COMPLEMENT_CE="${WEIGHT_COVERAGE_COMPLEMENT_CE:-0.0}"
export WEIGHT_COVERAGE_DENSE_KL="${WEIGHT_COVERAGE_DENSE_KL:-0.0}"
export COVERAGE_ROW_WEIGHT_MAX="${COVERAGE_ROW_WEIGHT_MAX:-8.0}"
export FIRST_POSITIVE_LATE_RANK="${FIRST_POSITIVE_LATE_RANK:-20}"
export FIRST_POSITIVE_LATE_MULTIPLIER="${FIRST_POSITIVE_LATE_MULTIPLIER:-1.0}"
export SEED="${SEED:-42625}"

exec bash "$(dirname "$0")/run_qa_m2_large_hit_oriented_smoke_gpu0_remote.sh"
