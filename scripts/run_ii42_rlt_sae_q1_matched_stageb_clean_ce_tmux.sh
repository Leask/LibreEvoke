#!/usr/bin/env bash

set -euo pipefail

# Q1 matched Stage-B continuation.
#
# This runner isolates the fairness-critical Q1-B experiment:
#   same rows/candidate_k/loss/seed, only init checkpoint changes.
# It intentionally uses a clean multi-positive CE objective on the fixed
# BM25+latent final profile. Quality-enhanced losses belong to Q1-B+ after the
# 9k matched comparison shows an init advantage.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"

Q1_STEPS="${Q1_STEPS:-2000}"
Q1_ST_AFTER="${Q1_ST_AFTER:-1}"
Q1_EVAL_EVERY="${Q1_EVAL_EVERY:-500}"
Q1_BATCH_SIZE="${Q1_BATCH_SIZE:-10}"
Q1_EVAL_BATCH_SIZE="${Q1_EVAL_BATCH_SIZE:-64}"
Q1_LR="${Q1_LR:-5.0e-6}"
Q1_CANDIDATE_K="${Q1_CANDIDATE_K:-160}"
Q1_N_FEATURES="${Q1_N_FEATURES:-16384}"
Q1_FEATURE_K="${Q1_FEATURE_K:-64}"
Q1_QUERY_FEATURE_K="${Q1_QUERY_FEATURE_K:-32}"
Q1_DOC_FEATURE_K="${Q1_DOC_FEATURE_K:-64}"
Q1_SAE_SCALE="${Q1_SAE_SCALE:-1.0}"
Q1_BM25_SCALE="${Q1_BM25_SCALE:-0.45}"
Q1_WEIGHTED_ROW_SAMPLING="${Q1_WEIGHTED_ROW_SAMPLING:-0}"
Q1_EXTRA_TRAIN_ARGS="${Q1_EXTRA_TRAIN_ARGS:-}"

BASE_RUN="${BASE_RUN:-ii42-m160a-stageb-direct-c6-official-dense-miss-v1}"
INIT_LABEL="${INIT_LABEL:-new_init}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-$RUNS_ROOT/ii42-rlt-sae-v1-small-stagea-v1/bm25sae_stagea_best.pt}"
STAGE_C_RUN="${STAGE_C_RUN:-ii42-rlt-sae-q1-${INIT_LABEL}-matched-b${Q1_STEPS}-clean-ce-v1}"
SESSION="${SESSION:-ii42_rlt_sae_q1_${INIT_LABEL}_matched_b${Q1_STEPS}_clean_ce_v1}"
SAVE_CHECKPOINT_STEPS="${SAVE_CHECKPOINT_STEPS:-}"
Q1_ROWS_LABEL="${Q1_ROWS_LABEL:-${BASE_RUN}:candidate${Q1_CANDIDATE_K}}"

if [ -z "$SAVE_CHECKPOINT_STEPS" ]; then
    if [ "$Q1_STEPS" -ge 9000 ]; then
        SAVE_CHECKPOINT_STEPS="1000,2000,5000,9000"
    elif [ "$Q1_STEPS" -ge 5000 ]; then
        SAVE_CHECKPOINT_STEPS="1000,2000,5000"
    elif [ "$Q1_STEPS" -ge 2000 ]; then
        SAVE_CHECKPOINT_STEPS="1000,2000"
    else
        SAVE_CHECKPOINT_STEPS="$Q1_STEPS"
    fi
fi

if [ ! -s "$INIT_CHECKPOINT" ]; then
    echo "missing init checkpoint: $INIT_CHECKPOINT" >&2
    echo "Pass INIT_CHECKPOINT for old_init/new_init matched comparisons." >&2
    exit 1
fi

Q1_WEIGHTED_ROW_SAMPLING_ARG=""
if [ "$Q1_WEIGHTED_ROW_SAMPLING" = "1" ]; then
    Q1_WEIGHTED_ROW_SAMPLING_ARG="--weighted-row-sampling"
fi

Q1_TRAIN_ARGS="\
--fusion-normalize-sae \
$Q1_WEIGHTED_ROW_SAMPLING_ARG \
--freeze-fusion-scales \
--initial-sae-scale $Q1_SAE_SCALE \
--initial-bm25-scale $Q1_BM25_SCALE \
--sae-score-mode latent_bm25 \
--latent-bm25-tf-transform sqrt \
--latent-bm25-query-transform sqrt \
--latent-bm25-length-mode sum \
--latent-bm25-k1 1.2 \
--latent-bm25-b 0.75 \
--loss-recall 0.0 \
--loss-single-ce 0.0 \
--loss-multi-ce 1.0 \
--loss-teacher-kl 0.0 \
--loss-complement 0.0 \
--loss-final-hard-pairwise 0.0 \
--loss-sae-hard-pairwise 0.0 \
--loss-final-bm25-noharm 0.0 \
--loss-sae-bm25-noharm 0.0 \
--loss-reconstruction 0.0 \
--loss-k-budget 0.0 \
--loss-scale-regularization 0.0 \
--selection-hit-k 20 \
--selection-hit-weight 1.0 \
--selection-mrr-weight 1.0 \
--selection-scale-drift-weight 0.0 \
--save-checkpoint-steps $SAVE_CHECKPOINT_STEPS \
--no-initial-eval \
$Q1_EXTRA_TRAIN_ARGS"

env \
    BASE_RUN="$BASE_RUN" \
    TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$BASE_RUN-candidate-rows}" \
    EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$BASE_RUN-eval-candidate-rows}" \
    INIT_CHECKPOINT="$INIT_CHECKPOINT" \
    STAGE_C_RUN="$STAGE_C_RUN" \
    SESSION="$SESSION" \
    STAGE_C_CHECKPOINT_ID="$STAGE_C_RUN" \
    STAGE_C_LINEAGE="RLT-SAE Q1 matched Stage-B clean CE: $INIT_LABEL ${Q1_STEPS} steps" \
    STAGE_C_EXPERIMENT_STAGE="Q1-B" \
    STAGE_C_ROWS_LABEL="$Q1_ROWS_LABEL" \
    STAGE_C_STEPS="$Q1_STEPS" \
    STAGE_C_ST_AFTER="$Q1_ST_AFTER" \
    STAGE_C_EVAL_EVERY="$Q1_EVAL_EVERY" \
    STAGE_C_BATCH_SIZE="$Q1_BATCH_SIZE" \
    STAGE_C_EVAL_BATCH_SIZE="$Q1_EVAL_BATCH_SIZE" \
    STAGE_C_LR="$Q1_LR" \
    STAGE_C_CANDIDATE_K="$Q1_CANDIDATE_K" \
    STAGE_C_N_FEATURES="$Q1_N_FEATURES" \
    STAGE_C_FEATURE_K="$Q1_FEATURE_K" \
    STAGE_C_QUERY_FEATURE_K="$Q1_QUERY_FEATURE_K" \
    STAGE_C_DOC_FEATURE_K="$Q1_DOC_FEATURE_K" \
    SKIP_FULL_EVAL="${SKIP_FULL_EVAL:-1}" \
    STAGE_C_ACCEL_ARGS="${STAGE_C_ACCEL_ARGS:---amp-dtype bf16 --matmul-precision high --optimizer-fused auto --torch-compile off}" \
    STAGE_C_TRAIN_EXTRA_ARGS="$Q1_TRAIN_ARGS" \
    "$SCRIPT_DIR/run_ii42_rlt_sae_v1_small_stageb_local_tmux.sh"
