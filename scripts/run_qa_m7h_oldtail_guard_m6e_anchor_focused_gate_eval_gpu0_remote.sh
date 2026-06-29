#!/usr/bin/env bash
set -Eeuo pipefail

# Focused gate eval for M7h against the current M6e recall anchor.

export REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
export M7C_TRAIN_RUN="${M7C_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m7h-oldtail-guard-q192d384-fromzero-b10000-v1}"
export CANDIDATE_LABEL_PREFIX="${CANDIDATE_LABEL_PREFIX:-m7h}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7h-oldtail-guard-m6e-anchor-focused-gate-eval-v1}"
export SESSION="${SESSION:-ii42_qa_m7h_oldtail_guard_m6e_anchor_focused_gate_eval_gpu0_v1}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-${REMOTE_ROOT}/logs}/${SESSION}.host.sh}"

exec bash "$(dirname "$0")/run_qa_m7c_m6e_unique_m6e_anchor_focused_gate_eval_gpu0_remote.sh"
