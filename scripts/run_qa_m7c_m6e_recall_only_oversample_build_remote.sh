#!/usr/bin/env bash
set -Eeuo pipefail

# Build M7c oversampled recall-memory root from M6e-teacher mined rows.
# This keeps the M6e/M6a training mass comparable: base rows + 16k replay rows.

export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT:-/home/huoju/leask}/runs}"
export INPUT_ROOT="${INPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7c-m6e-recall-only-hardneg-v1/data/train_weighted}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7c-m6e-recall-only-oversample-v1/data/train_weighted}"
export TARGET_MEMORY_ROWS="${TARGET_MEMORY_ROWS:-16000}"
export MEMORY_ROW_WEIGHT="${MEMORY_ROW_WEIGHT:-6.0}"
export SESSION="${SESSION:-ii42_qa_m7c_m6e_recall_only_oversample_build_v1}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT:-/home/huoju/leask}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT:-/home/huoju/leask}/logs}/${SESSION}.host.sh}"

exec bash "$(dirname "$0")/run_qa_m6a_recall_bucket_oversample_build_remote.sh"
