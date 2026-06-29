#!/usr/bin/env bash
set -Eeuo pipefail

# Gate eval for M4b family-balanced coverage checkpoints.

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M3C_FIXED_TRAIN_RUN="${M3C_FIXED_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m4b-familybalanced-fromzero-q128d256-b10000-v1}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m4b-familybalanced-gate-eval-v1}"
export SESSION="${SESSION:-ii42_qa_m4b_familybalanced_gate_eval_gpu0_v1}"
export LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
export CHECKPOINT_PREFIX="${CHECKPOINT_PREFIX:-m4b_familybalanced}"

exec bash "$(dirname "$0")/run_qa_m3c_fixedcov_gate_eval_gpu0_remote.sh"
