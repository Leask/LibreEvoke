#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

THRESHOLDS="${THRESHOLDS:-0.15 0.20 0.50 0.90 0.95 0.99}"
MAX_ROWS="${MAX_ROWS:-2500}"
RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s57-s47-broad-threshold-0p20-0p99_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s57_s47_broad_threshold_${RUN_NAME}}"

export THRESHOLDS
export MAX_ROWS
export RUN_NAME
export SESSION_NAME

exec "${SCRIPT_DIR}/run_rankstage_l2_s47_s44b_hidden_gate_threshold_sweep_gpu0.sh"
