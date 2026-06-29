#!/usr/bin/env bash
set -Eeuo pipefail

# M5e: recall-only dynamic hard-negative mining.
# Keep rows where the M5b teacher's first positive is outside top50, including
# top100 misses. This filters out mostly top20/top10 rank-only pressure.

export OUTPUT_ROOT="${OUTPUT_ROOT:-/home/huoju/leask/runs/ii42-qa-m5e-recall-only-hardneg-v1/data/train_weighted}"
export SESSION="${SESSION:-ii42_qa_m5e_recall_only_hardneg_mine_gpu0_v1}"
export LOG_PATH="${LOG_PATH:-/home/huoju/leask/logs/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-/home/huoju/leask/logs/${SESSION}.host.sh}"
export MIN_TEACHER_POSITIVE_RANK="${MIN_TEACHER_POSITIVE_RANK:-51}"
export MAX_TEACHER_POSITIVE_RANK="${MAX_TEACHER_POSITIVE_RANK:-0}"
export REQUIRE_TEACHER_MISS_BOUNDARY="${REQUIRE_TEACHER_MISS_BOUNDARY:-0}"
export MAX_MEMORY_ROWS_PER_FAMILY="${MAX_MEMORY_ROWS_PER_FAMILY:-0}"
export MAX_MEMORY_ROWS="${MAX_MEMORY_ROWS:-16000}"
export NOTE="${NOTE:-M5e_recall_only_teacher_positive_rank_ge_51_train_root_only}"

exec bash "$(dirname "$0")/run_qa_m5d_dynamic_hardneg_mine_remote.sh"
