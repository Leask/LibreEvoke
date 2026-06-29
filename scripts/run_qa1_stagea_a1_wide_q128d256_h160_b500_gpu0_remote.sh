#!/usr/bin/env bash
set -Eeuo pipefail

# Qa1-A1 wide active-k probe on the regenerated H160 v2 root.
# This wrapper keeps the launch command short and reproducible; the base
# launcher still creates one detached tmux session on remote GPU0 only.

export RUN_NAME="${RUN_NAME:-ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b500-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa1-A1-wide-v2}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q128d256_recon_auxk_h160_v2}"
export LINEAGE="${LINEAGE:-Qa1-A1-wide-v2-H160-from-zero-sparsedot-ce-q128d256}"
export LOG_LABEL="${LOG_LABEL:-Qa1-A1-wide-v2-q128d256-H160}"

export QA_ROOT="${QA_ROOT:-/home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1}"
export QA_MANIFEST="${QA_MANIFEST:-${QA_ROOT}/manifests/qa0_manifest_index_v2.json}"
export TRAIN_ROOT="${TRAIN_ROOT:-${QA_ROOT}/data/qa_train_root_v2}"
export COVERAGE_ROOT="${COVERAGE_ROOT:-${TRAIN_ROOT}}"
export EVAL_ROOT="${EVAL_ROOT:-${QA_ROOT}/data/qa_dev_proxy_v2}"

export MAX_STEPS="${MAX_STEPS:-500}"
export EVAL_EVERY="${EVAL_EVERY:-250}"
export SAVE_EVERY="${SAVE_EVERY:-250}"
export COVERAGE_QUERY_ACTIVE_K="${COVERAGE_QUERY_ACTIVE_K:-128}"
export COVERAGE_DOC_ACTIVE_K="${COVERAGE_DOC_ACTIVE_K:-256}"
export COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-8}"
export COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-4096}"

exec bash "$(dirname "$0")/run_qa1_stagea_a1_sparse_dot_ce_gpu0_remote.sh"
