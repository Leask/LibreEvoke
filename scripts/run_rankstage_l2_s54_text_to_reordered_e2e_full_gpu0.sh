#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
TEXT_MAX_ROWS="${TEXT_MAX_ROWS:-12531}"
RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s54-text-to-reordered-e2e-full_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s54_text_e2e_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}}"
TEXT_SUBSET_ROOT="${TEXT_SUBSET_ROOT:-${OUTPUT_ROOT}/text_subset/q1_heldout_text_subset_h160_full}"
EMBEDDED_ROOT="${EMBEDDED_ROOT:-${OUTPUT_ROOT}/embedded_candidate_root/q1_heldout_pplx_subset_h160_full}"
SUMMARY_FILENAME="${SUMMARY_FILENAME:-s54_text_to_reordered_e2e_summary.json}"

export REMOTE_ROOT
export RUNS_ROOT
export TEXT_MAX_ROWS
export RUN_NAME
export SESSION_NAME
export OUTPUT_ROOT
export TEXT_SUBSET_ROOT
export EMBEDDED_ROOT
export SUMMARY_FILENAME

exec "${SCRIPT_DIR}/run_rankstage_l2_s52_text_to_reordered_e2e_gpu0.sh"
