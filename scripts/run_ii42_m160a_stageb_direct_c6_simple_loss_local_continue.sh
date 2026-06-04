#!/usr/bin/env bash

set -euo pipefail

# M160A C6 simple-loss probe.
#
# This reuses the materialized C6 official dense-miss candidate rows, but
# starts from the clean broad Stage-B checkpoint instead of the already-trained
# complex C6 checkpoint. The objective is intentionally small:
#
#   L = multi-positive CE(BM25+SAE fused scores, qrels)
#
# Fusion scales are frozen so this run isolates representation updates instead
# of learning a second global score calibrator.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"

BASE_RUN="${BASE_RUN:-ii42-m160a-stageb-direct-c6-official-dense-miss-v1}"
BROAD_STAGE_B_RUN="${BROAD_STAGE_B_RUN:-bm25sae-m160a-latest-stageb-direct-v1}"
STAGE_C_RUN="${STAGE_C_RUN:-ii42-m160a-stageb-direct-c6-simple-loss-v1}"
SESSION="${SESSION:-ii42_m160a_stageb_direct_c6_simple_loss_v1}"

export BASE_RUN
export STAGE_C_RUN
export SESSION
export TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$BASE_RUN-candidate-rows}"
export EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$BASE_RUN-eval-candidate-rows}"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-$RUNS_ROOT/$BROAD_STAGE_B_RUN/bm25sae_stageb_best.pt}"
export OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$STAGE_C_RUN}"
export EVAL_OUTPUT="${EVAL_OUTPUT:-$RUNS_ROOT/$STAGE_C_RUN-full-corpus-eval}"

export STAGE_C_STEPS="${STAGE_C_STEPS:-9000}"
export STAGE_C_ST_AFTER="${STAGE_C_ST_AFTER:-1}"
export STAGE_C_BATCH_SIZE="${STAGE_C_BATCH_SIZE:-10}"
export STAGE_C_CANDIDATE_K="${STAGE_C_CANDIDATE_K:-160}"
export STAGE_C_EVAL_EVERY="${STAGE_C_EVAL_EVERY:-1000}"

export STAGE_C_CLEARML_TASK_NAME="${STAGE_C_CLEARML_TASK_NAME:-$STAGE_C_RUN}"

export STAGE_C_TRAIN_EXTRA_ARGS="${STAGE_C_TRAIN_EXTRA_ARGS:-\
--fusion-normalize-sae \
--weighted-row-sampling \
--freeze-fusion-scales \
--initial-sae-scale 1.0 \
--initial-bm25-scale 0.45 \
--loss-recall 0.0 \
--loss-single-ce 0.0 \
--loss-multi-ce 1.0 \
--loss-teacher-kl 0.0 \
--loss-complement 0.0 \
--loss-final-hard-pairwise 0.0 \
--loss-sae-hard-pairwise 0.0 \
--loss-reconstruction 0.0 \
--loss-k-budget 0.0 \
--loss-scale-regularization 0.0 \
--selection-hit-k 20 \
--selection-hit-weight 1.3 \
--selection-mrr-weight 0.8 \
--selection-scale-drift-weight 0.0}"

exec "$SCRIPT_DIR/run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh"
