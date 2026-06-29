#!/usr/bin/env bash
set -Eeuo pipefail

# M5f: dynamic hard-negative mining with a per-family cap to reduce FIQA-heavy
# dominance observed in M5d mined rows.

export OUTPUT_ROOT="${OUTPUT_ROOT:-/home/huoju/leask/runs/ii42-qa-m5f-familybalanced-hardneg-v1/data/train_weighted}"
export SESSION="${SESSION:-ii42_qa_m5f_familybalanced_hardneg_mine_gpu0_v1}"
export LOG_PATH="${LOG_PATH:-/home/huoju/leask/logs/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-/home/huoju/leask/logs/${SESSION}.host.sh}"
export MIN_TEACHER_POSITIVE_RANK="${MIN_TEACHER_POSITIVE_RANK:-0}"
export MAX_MEMORY_ROWS_PER_FAMILY="${MAX_MEMORY_ROWS_PER_FAMILY:-1200}"
export MAX_MEMORY_ROWS="${MAX_MEMORY_ROWS:-16000}"
export NOTE="${NOTE:-M5f_family_capped_max_1200_memory_rows_per_source_family_train_root_only}"

exec bash "$(dirname "$0")/run_qa_m5d_dynamic_hardneg_mine_remote.sh"
