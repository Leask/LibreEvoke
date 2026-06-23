#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B8 smoke: detached IDF weighting on the sparse_dot branch.
# Defaults to the planned query-side variant:
#   sparse_dot_idf = dot(query_z * idf^0.5, doc_z)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

B8_MODE="${B8_MODE:-query}"
B8_GAMMA="${B8_GAMMA:-0.5}"
B8_SUFFIX="${B8_SUFFIX:-${B8_MODE}-gamma05}"

export RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b8-idf-${B8_SUFFIX}-a1-h160-clean-ce-q64d96-b3000-v1}"
export RUN_LABEL="${RUN_LABEL:-Q2 Stage-B B8 IDF weighted sparse_dot ${B8_MODE} gamma ${B8_GAMMA}}"
export TRAIN_STEPS="${TRAIN_STEPS:-3000}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000,2500,3000}"
export TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
export TORCH_COMPILE="${TORCH_COMPILE:-off}"
export SPARSE_DOT_IDF_MODE="${SPARSE_DOT_IDF_MODE:-${B8_MODE}}"
export SPARSE_DOT_IDF_GAMMA="${SPARSE_DOT_IDF_GAMMA:-${B8_GAMMA}}"
export LOSS_HIGH_DF_REGULARIZATION="${LOSS_HIGH_DF_REGULARIZATION:-0.0}"
export HIGH_DF_REGULARIZATION_THRESHOLD="${HIGH_DF_REGULARIZATION_THRESHOLD:-0.12}"
export CHECKPOINT_STAGE="${CHECKPOINT_STAGE:-stage_b_b8_idf_weighted_sparse_dot}"
export LINEAGE="${LINEAGE:-Q2 Stage-B B8 sparse_dot IDF ablation from A1-anneal best; H160 clean CE; no high-DF regularization}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Q2-StageB-B8}"
export STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q2-stageb-b8:h160-clean:a1-init:b-m310:sparse-dot-idf-${B8_MODE}-g${B8_GAMMA}}"

exec bash "${SCRIPT_DIR}/run_q2_stageb_b2_main_clean_ce_gpu0.sh"
