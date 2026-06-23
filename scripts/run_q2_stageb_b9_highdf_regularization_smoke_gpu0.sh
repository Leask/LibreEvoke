#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B9 smoke: weak differentiable high-DF regularization.
# This is a post-main ablation only. Do not use as a default Stage-B path.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

B9_LAMBDA="${B9_LAMBDA:-1e-4}"
B9_THRESHOLD="${B9_THRESHOLD:-0.12}"
B9_STEPS="${B9_STEPS:-2000}"

export RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b9-highdf-reg-lambda1e4-a1-h160-clean-ce-q64d96-b2000-v1}"
export RUN_LABEL="${RUN_LABEL:-Q2 Stage-B B9 high-DF regularization lambda ${B9_LAMBDA}}"
export TRAIN_STEPS="${TRAIN_STEPS:-${B9_STEPS}}"
export TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000}"
export TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
export TORCH_COMPILE="${TORCH_COMPILE:-off}"
export SPARSE_DOT_IDF_MODE="${SPARSE_DOT_IDF_MODE:-none}"
export SPARSE_DOT_IDF_GAMMA="${SPARSE_DOT_IDF_GAMMA:-0.0}"
export LOSS_HIGH_DF_REGULARIZATION="${LOSS_HIGH_DF_REGULARIZATION:-${B9_LAMBDA}}"
export HIGH_DF_REGULARIZATION_THRESHOLD="${HIGH_DF_REGULARIZATION_THRESHOLD:-${B9_THRESHOLD}}"
export CHECKPOINT_STAGE="${CHECKPOINT_STAGE:-stage_b_b9_high_df_regularization}"
export LINEAGE="${LINEAGE:-Q2 Stage-B B9 high-DF regularization ablation from A1-anneal best; H160 clean CE; no sparse-dot IDF}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Q2-StageB-B9}"
export STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q2-stageb-b9:h160-clean:a1-init:b-m310:highdf-reg-lambda-${B9_LAMBDA}}"

exec bash "${SCRIPT_DIR}/run_q2_stageb_b2_main_clean_ce_gpu0.sh"
