#!/usr/bin/env bash
set -Eeuo pipefail

# Gate eval for M7a M6e seed-repeat checkpoints.

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M3C_FIXED_TRAIN_RUN="${M3C_FIXED_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m7a-m6e-seed-repeat-q192d384-fromzero-b10000-v1}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7a-m6e-seed-repeat-gate-eval-v1}"
export SESSION="${SESSION:-ii42_qa_m7a_m6e_seed_repeat_gate_eval_gpu0_v1}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.host.sh}"
export CHECKPOINT_PREFIX="${CHECKPOINT_PREFIX:-m7a_m6e_seed_repeat_q192d384}"

exec bash "$(dirname "$0")/run_qa_m3c_fixedcov_gate_eval_gpu0_remote.sh"
