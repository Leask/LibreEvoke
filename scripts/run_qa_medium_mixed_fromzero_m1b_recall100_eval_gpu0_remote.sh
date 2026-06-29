#!/usr/bin/env bash
set -Eeuo pipefail

# Recall-oriented M1b eval. This writes to a separate output root and relies on
# rank_metrics including hit@50/hit@100.

export SESSION="${SESSION:-ii42_qa_medium_mixed_fromzero_m1b_recall100_eval_gpu0_v1}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/home/huoju/leask/runs/ii42-qa-medium-mixed-fromzero-m1b-recall100-eval-v1}"
export LOG_PATH="${LOG_PATH:-/home/huoju/leask/logs/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-/home/huoju/leask/logs/${SESSION}.host.sh}"

exec bash "$(dirname "$0")/run_qa_medium_mixed_fromzero_m1b_fullold_eval_gpu0_remote.sh"
