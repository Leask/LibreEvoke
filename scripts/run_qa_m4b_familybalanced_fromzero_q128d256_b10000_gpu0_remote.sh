#!/usr/bin/env bash
set -Eeuo pipefail

# M4b from-zero 0-10k run:
# M3c fixedcov objective plus family-balanced coverage batch sampling.

export RUN_NAME="${RUN_NAME:-ii42-qa-m4b-familybalanced-fromzero-q128d256-b10000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M4b-familybalanced-fromzero-10000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_rankneutral_retrieval100_hit_fixedcov_familybalanced_fromzero}"
export LINEAGE="${LINEAGE:-Qa-M4b_familybalanced_fixedcov_fromzero_q128d256_10000_steps}"
export LOG_LABEL="${LOG_LABEL:-Qa-M4b-familybalanced-fromzero-top100-q128d256}"

export SESSION="${SESSION:-ii42_qa_m4b_familybalanced_fromzero_gpu0_b10000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT:-/home/huoju/leask/runs}/${RUN_NAME}}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-/home/huoju/leask/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-/home/huoju/leask/logs}/${SESSION}.host.sh}"

export MAX_STEPS="${MAX_STEPS:-10000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000,2500,3000,3500,4000,4500,5000,5500,6000,6500,7000,7500,8000,8500,9000,9500,10000}"

export COVERAGE_BATCH_SAMPLING="${COVERAGE_BATCH_SAMPLING:-family_balanced}"
export WEIGHT_COVERAGE_ADMISSION_NOHARM="${WEIGHT_COVERAGE_ADMISSION_NOHARM:-0.0}"

exec bash "$(dirname "$0")/run_qa_m3c_fixedcov_fromzero_q128d256_b10000_gpu0_remote.sh"
