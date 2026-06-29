#!/usr/bin/env bash
set -Eeuo pipefail

# Qa M1b full-old + new from-zero q128/d256 run.
# It preserves the Qa1 recipe and changes only data/run metadata plus the
# longer max step budget needed to compare 3000 and post-3000 checkpoints.

export RUN_NAME="${RUN_NAME:-ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M1b-fullold-new-from-zero}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_medium_source_doc_fullold_v1}"
export LINEAGE="${LINEAGE:-Qa-M1b-fromzero-q128d256-full-old-plus-leakage-safe-source-doc-medium}"
export LOG_LABEL="${LOG_LABEL:-Qa-M1b-fullold-new-fromzero-q128d256}"

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export QA_ROOT="${QA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1}"
export QA_MANIFEST="${QA_MANIFEST:-${QA_ROOT}/manifests/qa0_manifest_index_v2.json}"
export M1B_DATA_ROOT="${M1B_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1}"
export TRAIN_ROOT="${TRAIN_ROOT:-${M1B_DATA_ROOT}/data/full_old_plus_new/train}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${QA_ROOT}/data/qa_dev_proxy_v2}"

export SESSION="${SESSION:-ii42_qa_medium_mixed_fromzero_m1b_fullold_q128d256_gpu0_b6000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

export MAX_STEPS="${MAX_STEPS:-6000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000,2500,3000,3400,4000,5000,6000}"
export BATCH_SIZE="${BATCH_SIZE:-384}"
export LR="${LR:-1.0e-4}"
export COVERAGE_QUERY_ACTIVE_K="${COVERAGE_QUERY_ACTIVE_K:-128}"
export COVERAGE_DOC_ACTIVE_K="${COVERAGE_DOC_ACTIVE_K:-256}"
export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-8192}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export CANDIDATE_EVAL_BATCH_SIZE="${CANDIDATE_EVAL_BATCH_SIZE:-64}"
export SEED="${SEED:-42061}"

exec bash "$(dirname "$0")/run_qa1_stagea_a1_wide_q128d256_h160_b3000_gpu0_remote.sh"
