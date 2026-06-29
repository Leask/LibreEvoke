#!/usr/bin/env bash
set -Eeuo pipefail

# Gate eval for M6d threshold-focused checkpoints.

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M3C_FIXED_TRAIN_RUN="${M3C_FIXED_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m6d-threshold-focused-fromzero-q128d256-b10000-v1}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m6d-threshold-focused-gate-eval-v1}"
export SESSION="${SESSION:-ii42_qa_m6d_threshold_focused_gate_eval_gpu0_v1}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.host.sh}"
export CHECKPOINT_PREFIX="${CHECKPOINT_PREFIX:-m6d_threshold_focused}"

exec bash "$(dirname "$0")/run_qa_m3c_fixedcov_gate_eval_gpu0_remote.sh"
