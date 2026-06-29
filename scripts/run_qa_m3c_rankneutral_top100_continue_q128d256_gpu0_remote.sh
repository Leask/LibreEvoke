#!/usr/bin/env bash
set -Eeuo pipefail

# M3c controlled continuation from the full step6000 checkpoint.
# Continues the same run state to step10000 with a smaller LR, saving every
# 500 global steps for gate evaluation.

export RUN_NAME="${RUN_NAME:-ii42-qa-m3c-rankneutral-top100-continue-q128d256-s6000-b10000-lr2e5-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M3c-rankneutral-top100-continue-6000-10000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_rankneutral_retrieval100_hit_continue_lr2e5}"
export LINEAGE="${LINEAGE:-Qa-M3c_continue_from_step6000_m2a_weighted_top100_hit_rankneutral_10000_steps_lr2e5}"
export LOG_LABEL="${LOG_LABEL:-Qa-M3c-continue-rankneutral-top100-q128d256-lr2e5}"

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M2A_DATA_ROOT="${M2A_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m2a-noharm-repair-v1}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M2A_DATA_ROOT}/data/m2a_noharm_repair/train_weighted}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/dev}"
export M3C_FULL_TRAIN_RUN="${M3C_FULL_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m3c-rankneutral-top100-full-q128d256-b6000-v1}"

export SESSION="${SESSION:-ii42_qa_m3c_rankneutral_top100_continue_gpu0_b10000_lr2e5_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
export RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-${M3C_FULL_TRAIN_RUN}/bm25sae_stagea_step6000.pt}"
export OVERRIDE_RESUME_OPTIMIZER_LR="${OVERRIDE_RESUME_OPTIMIZER_LR:-1}"

export MAX_STEPS="${MAX_STEPS:-10000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-6500,7000,7500,8000,8500,9000,9500,10000}"
export BATCH_SIZE="${BATCH_SIZE:-384}"
export LR="${LR:-2.0e-5}"
export RETRIEVAL_K="${RETRIEVAL_K:-100}"

export WEIGHT_COVERAGE_RECALL="${WEIGHT_COVERAGE_RECALL:-0.25}"
export WEIGHT_FIRST_POSITIVE="${WEIGHT_FIRST_POSITIVE:-0.0}"
export WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.0}"
export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-8192}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export SEED="${SEED:-42625}"

exec bash "$(dirname "$0")/run_qa_m2_large_hit_oriented_smoke_gpu0_remote.sh"
