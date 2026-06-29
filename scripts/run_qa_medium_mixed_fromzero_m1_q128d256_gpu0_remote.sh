#!/usr/bin/env bash
set -Eeuo pipefail

# Qa M1 medium mixed from-zero q128/d256 run.
# This wrapper reuses the Qa1-A1-wide Stage-A recipe and changes only the data
# root/run metadata for the medium source-doc + old replay experiment.

export RUN_NAME="${RUN_NAME:-ii42-qa-medium-mixed-fromzero-m1-q128d256-b3000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M1-medium-mixed-from-zero}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_medium_source_doc_old4_v1}"
export LINEAGE="${LINEAGE:-Qa-M1-fromzero-q128d256-leakage-safe-source-doc-medium-old4}"
export LOG_LABEL="${LOG_LABEL:-Qa-M1-medium-mixed-fromzero-q128d256}"

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export QA_ROOT="${QA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1}"
export QA_MANIFEST="${QA_MANIFEST:-${QA_ROOT}/manifests/qa0_manifest_index_v2.json}"
export MEDIUM_ROOT="${MEDIUM_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1-v1}"
export TRAIN_ROOT="${TRAIN_ROOT:-${MEDIUM_ROOT}/data/old4/train}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${QA_ROOT}/data/qa_dev_proxy_v2}"

export SESSION="${SESSION:-ii42_qa_medium_mixed_fromzero_m1_q128d256_gpu0_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
export LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

export MAX_STEPS="${MAX_STEPS:-3000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000,2500,3000}"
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
