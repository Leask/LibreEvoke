#!/usr/bin/env bash
set -euo pipefail

# M559 combines the M558 teacher-top1 competition loss with M555 pairwise
# dense-order loss.  It is a qrels-free DREAM-lite proxy over the M551
# locked-support residual posting encoder.

export EXPERIMENT_LABEL="${EXPERIMENT_LABEL:-m559}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m559-top1-pairwise-posting-v1}"
export TOP1_WEIGHT="${TOP1_WEIGHT:-0.10}"
export PAIRWISE_WEIGHT="${PAIRWISE_WEIGHT:-0.20}"
export UTILITY_WEIGHT="${UTILITY_WEIGHT:-0.0}"
export SELECTION_TOP1_WEIGHT="${SELECTION_TOP1_WEIGHT:-0.10}"
export SELECTION_PAIRWISE_WEIGHT="${SELECTION_PAIRWISE_WEIGHT:-0.0}"
export SELECTION_UTILITY_WEIGHT="${SELECTION_UTILITY_WEIGHT:-0.0}"
export HIDDEN_DIMS="${HIDDEN_DIMS:-768}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-0.0125}"
export SEED="${SEED:-552}"
export RUN_NAME="${RUN_NAME:-top1_w${TOP1_WEIGHT}_pairwise_w${PAIRWISE_WEIGHT}_seed${SEED}}"
export JSON_NAME="${JSON_NAME:-m559_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m559_${RUN_NAME}.md}"

exec bash scripts/run_m558_top1_competition_posting_spark.sh
