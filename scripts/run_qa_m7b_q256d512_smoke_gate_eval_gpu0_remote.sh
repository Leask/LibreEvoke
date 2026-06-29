#!/usr/bin/env bash
set -Eeuo pipefail

# Gate eval for the M7b q256/d512 smoke.

export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT:-/home/huoju/leask}/runs}"
export M7B_TRAIN_RUN="${M7B_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m7b-q256d512-smoke-fromzero-b1000-v1}"
export M7B_LABEL_PREFIX="${M7B_LABEL_PREFIX:-m7b_q256d512}"
export M7B_DISPLAY_NAME="${M7B_DISPLAY_NAME:-M7b-q256d512-smoke}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7b-q256d512-smoke-gate-eval-v1}"
export SESSION="${SESSION:-ii42_qa_m7b_q256d512_smoke_gate_eval_gpu0_v1}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT:-/home/huoju/leask}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT:-/home/huoju/leask}/logs}/${SESSION}.host.sh}"

exec bash "$(dirname "$0")/run_qa_m7b_q224d448_smoke_gate_eval_gpu0_remote.sh"
