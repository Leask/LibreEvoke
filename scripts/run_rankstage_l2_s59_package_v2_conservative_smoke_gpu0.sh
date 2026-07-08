#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
PACKAGE_ROOT="${PACKAGE_ROOT:-${RUNS_ROOT}/rankstage-l2-s58-package-v2}"
S54_EMBEDDED_ROOT="${S54_EMBEDDED_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_heldout_pplx_candidate_root_h160_clean}"
MAX_ROWS="${MAX_ROWS:-256}"
GATE_THRESHOLD="${GATE_THRESHOLD:-0.99}"
RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s59-package-v2-conservative-smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s59_package_v2_conservative_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}}"
SUMMARY_FILENAME="${SUMMARY_FILENAME:-s59_package_v2_conservative_smoke_summary.json}"

if [[ ! -s "${PACKAGE_ROOT}/rankstage_l2_atom_hidden_gate_package_manifest.json" ]]; then
  echo "missing package manifest: ${PACKAGE_ROOT}/rankstage_l2_atom_hidden_gate_package_manifest.json" >&2
  exit 1
fi

export REMOTE_ROOT
export RUNS_ROOT
export S54_EMBEDDED_ROOT
export MAX_ROWS
export GATE_THRESHOLD
export RUN_NAME
export SESSION_NAME
export OUTPUT_ROOT
export SUMMARY_FILENAME

exec "${SCRIPT_DIR}/run_rankstage_l2_s56_s54_full_apply_export_t0p99_gpu0.sh"
