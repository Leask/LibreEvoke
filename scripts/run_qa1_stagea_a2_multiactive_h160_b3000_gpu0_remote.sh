#!/usr/bin/env bash
set -Eeuo pipefail

# Qa1-A2 multi-active long probe on regenerated H160 v2.

export RUN_NAME="${RUN_NAME:-ii42-qa1-stagea-a2-multiactive-q96d192-q128d256-q64d96-h160-b3000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa1-A2-long-v2}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-multiactive_sparse_dot_ce_q96d192_plus_q128d256_q64d96_h160_v2_long}"
export LINEAGE="${LINEAGE:-Qa1-A2-long-v2-H160-from-zero-multiactive-sparsedot-ce}"
export LOG_LABEL="${LOG_LABEL:-Qa1-A2-long-v2-multiactive-H160}"

export QA_ROOT="${QA_ROOT:-/home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1}"
export QA_MANIFEST="${QA_MANIFEST:-${QA_ROOT}/manifests/qa0_manifest_index_v2.json}"
export TRAIN_ROOT="${TRAIN_ROOT:-${QA_ROOT}/data/qa_train_root_v2}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${QA_ROOT}/data/qa_dev_proxy_v2}"

export MAX_STEPS="${MAX_STEPS:-3000}"
export EVAL_EVERY="${EVAL_EVERY:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export COVERAGE_QUERY_ACTIVE_K="${COVERAGE_QUERY_ACTIVE_K:-96}"
export COVERAGE_DOC_ACTIVE_K="${COVERAGE_DOC_ACTIVE_K:-192}"
export WEIGHT_MULTIACTIVE_WIDE_CE="${WEIGHT_MULTIACTIVE_WIDE_CE:-0.125}"
export MULTIACTIVE_WIDE_QUERY_K="${MULTIACTIVE_WIDE_QUERY_K:-128}"
export MULTIACTIVE_WIDE_DOC_K="${MULTIACTIVE_WIDE_DOC_K:-256}"
export WEIGHT_MULTIACTIVE_NARROW_CE="${WEIGHT_MULTIACTIVE_NARROW_CE:-0.05}"
export MULTIACTIVE_NARROW_QUERY_K="${MULTIACTIVE_NARROW_QUERY_K:-64}"
export MULTIACTIVE_NARROW_DOC_K="${MULTIACTIVE_NARROW_DOC_K:-96}"
export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-4096}"
export MAX_CANDIDATE_EVAL_ROWS="${MAX_CANDIDATE_EVAL_ROWS:-4096}"
export CANDIDATE_EVAL_BATCH_SIZE="${CANDIDATE_EVAL_BATCH_SIZE:-64}"

exec bash "$(dirname "$0")/run_qa1_stagea_a1_sparse_dot_ce_gpu0_remote.sh"
