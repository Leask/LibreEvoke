#!/usr/bin/env bash
set -Eeuo pipefail

# M7c: mine unique recall-error rows with the current M6e recall anchor.
# This is data preparation only. It does not start training.

export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT:-/home/huoju/leask}/runs}"
export BASE_ROOT="${BASE_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/train}"
export TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7c-m6e-recall-only-hardneg-v1/data/train_weighted}"
export SESSION="${SESSION:-ii42_qa_m7c_m6e_recall_only_hardneg_mine_gpu0_v1}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT:-/home/huoju/leask}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT:-/home/huoju/leask}/logs}/${SESSION}.host.sh}"

export MIN_TEACHER_POSITIVE_RANK="${MIN_TEACHER_POSITIVE_RANK:-51}"
export MAX_TEACHER_POSITIVE_RANK="${MAX_TEACHER_POSITIVE_RANK:-0}"
export REQUIRE_TEACHER_MISS_BOUNDARY="${REQUIRE_TEACHER_MISS_BOUNDARY:-0}"
export MAX_MEMORY_ROWS_PER_FAMILY="${MAX_MEMORY_ROWS_PER_FAMILY:-0}"
export MAX_MEMORY_ROWS="${MAX_MEMORY_ROWS:-16000}"
export MAX_PAIRS_PER_ROW="${MAX_PAIRS_PER_ROW:-6}"
export MAX_TEACHER_MARGIN="${MAX_TEACHER_MARGIN:-6.0}"
export MEMORY_ROW_WEIGHT="${MEMORY_ROW_WEIGHT:-3.0}"
export SCORE_FAMILY="${SCORE_FAMILY:-sae}"
export NOTE="${NOTE:-M7c_M6e_step4000_recall_only_teacher_positive_rank_ge_51_m2_large_train}"

exec bash "$(dirname "$0")/run_qa_m5d_dynamic_hardneg_mine_remote.sh"
