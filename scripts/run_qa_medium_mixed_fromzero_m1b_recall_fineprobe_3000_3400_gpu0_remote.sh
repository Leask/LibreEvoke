#!/usr/bin/env bash
set -Eeuo pipefail

# Qa M1b recall fine-probe.
#
# Continue the full-old + new q128/d256 run from the coarse best-recall
# checkpoint at step3000, then save every 50 steps through 3400. This is a
# narrow probe for locating a recall/admission peak before the coarse step3400
# checkpoint starts to decline.

export RUN_NAME="${RUN_NAME:-ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-recall-fineprobe-3000-3400-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M1b-recall-fineprobe}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_fullold_new_recall_fineprobe_3000_3400}"
export LINEAGE="${LINEAGE:-Qa-M1b-resume-fullold-new-step3000-recall-fineprobe}"
export LOG_LABEL="${LOG_LABEL:-Qa-M1b-recall-fineprobe-q128d256-step3000-to-3400}"

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export TRAIN_RUN_ROOT="${TRAIN_RUN_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1}"
export RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-${TRAIN_RUN_ROOT}/bm25sae_stagea_step3000.pt}"

export SESSION="${SESSION:-ii42_qa_medium_mixed_fromzero_m1b_recall_fineprobe_3000_3400_gpu0_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

export MAX_STEPS="${MAX_STEPS:-3400}"
export EVAL_EVERY="${EVAL_EVERY:-50}"
export SAVE_EVERY="${SAVE_EVERY:-50}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-3050,3100,3150,3200,3250,3300,3350,3400}"
export BATCH_SIZE="${BATCH_SIZE:-384}"
export LR="${LR:-1.0e-4}"
export COVERAGE_QUERY_ACTIVE_K="${COVERAGE_QUERY_ACTIVE_K:-128}"
export COVERAGE_DOC_ACTIVE_K="${COVERAGE_DOC_ACTIVE_K:-256}"
export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-8192}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export CANDIDATE_EVAL_BATCH_SIZE="${CANDIDATE_EVAL_BATCH_SIZE:-64}"
export SEED="${SEED:-42061}"

exec bash "$(dirname "$0")/run_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_remote.sh"
