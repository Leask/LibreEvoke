#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TEXT_MAX_ROWS="${TEXT_MAX_ROWS:-512}"
RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s53-text-to-reordered-e2e-n${TEXT_MAX_ROWS}_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s53_text_e2e_${RUN_NAME}}"
SUMMARY_FILENAME="${SUMMARY_FILENAME:-s53_text_to_reordered_e2e_summary.json}"

export TEXT_MAX_ROWS
export RUN_NAME
export SESSION_NAME
export SUMMARY_FILENAME

exec "${SCRIPT_DIR}/run_rankstage_l2_s52_text_to_reordered_e2e_gpu0.sh"
