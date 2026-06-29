#!/usr/bin/env bash
set -Eeuo pipefail

# Build M7g additive recall-memory root:
# base rows + full old M6a/M5e memory replay + small low-weight M7c memory.

export REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"

export BASE_ROOT="${BASE_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/train}"
export OLD_MEMORY_ROOT="${OLD_MEMORY_ROOT:-${RUNS_ROOT}/ii42-qa-m5e-recall-only-hardneg-v1/data/train_weighted}"
export NEW_MEMORY_ROOT="${NEW_MEMORY_ROOT:-${RUNS_ROOT}/ii42-qa-m7c-m6e-recall-only-hardneg-v1/data/train_weighted}"
export OLD_MEMORY_TARGET_ROWS="${OLD_MEMORY_TARGET_ROWS:-16000}"
export NEW_MEMORY_TARGET_ROWS="${NEW_MEMORY_TARGET_ROWS:-2000}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7g-additive-recall-memory-v1/data/train_weighted}"
export MEMORY_ROW_WEIGHT="${MEMORY_ROW_WEIGHT:-6.0}"
export OLD_MEMORY_ROW_WEIGHT="${OLD_MEMORY_ROW_WEIGHT:-6.0}"
export NEW_MEMORY_ROW_WEIGHT="${NEW_MEMORY_ROW_WEIGHT:-3.0}"
export NOTE="${NOTE:-M7g_additive_old16000_new2000_lowweight}"
export SESSION="${SESSION:-ii42_qa_m7g_additive_recall_memory_build_v1}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.host.sh}"

exec bash "$(dirname "$0")/run_qa_m7f_anchor_union_recall_memory_build_remote.sh"
