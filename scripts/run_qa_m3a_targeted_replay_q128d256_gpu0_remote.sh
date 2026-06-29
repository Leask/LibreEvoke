#!/usr/bin/env bash
set -Eeuo pipefail

# M3a from-zero targeted replay probe:
# - family/data weighting focuses on scidocs/hotpotqa no-harm repair
# - keeps the M2a-style top10 retrieval loss to isolate data targeting

export RUN_NAME="${RUN_NAME:-ii42-qa-m3a-targeted-replay-q128d256-b1000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M3a-targeted-replay}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_targeted_replay_top10_hit_probe}"
export LINEAGE="${LINEAGE:-Qa-M3a_fromzero_targeted_scidocs_hotpotqa_replay_m2_large_weighted}"
export LOG_LABEL="${LOG_LABEL:-Qa-M3a-targeted-replay-q128d256}"

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M3_DATA_ROOT="${M3_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m3-multistrategy-v1}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M3_DATA_ROOT}/data/m3a_targeted_replay/train_weighted}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/dev}"

export SESSION="${SESSION:-ii42_qa_m3a_targeted_replay_gpu0_b1000_v1}"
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
export RETRIEVAL_K="${RETRIEVAL_K:-10}"

export WEIGHT_COVERAGE_RECALL="${WEIGHT_COVERAGE_RECALL:-0.20}"
export WEIGHT_FIRST_POSITIVE="${WEIGHT_FIRST_POSITIVE:-0.25}"
export WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.0}"
export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-8192}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export SEED="${SEED:-42625}"

exec bash "$(dirname "$0")/run_qa_m2_large_hit_oriented_smoke_gpu0_remote.sh"
