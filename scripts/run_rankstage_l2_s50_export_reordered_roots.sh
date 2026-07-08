#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s50-reordered-broad_$(date -u +%Y%m%dT%H%M%SZ)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}}"
APPLY_ROWS="${APPLY_ROWS:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s49b-apply-export-broad_20260708T115609Z/rankstage_l2_atom_hidden_gate_apply_rows.jsonl}"
SIDECAR_MODE="${SIDECAR_MODE:-symlink}"
FORCE="${FORCE:-0}"

if [[ ! -s "${APPLY_ROWS}" ]]; then
  echo "missing apply rows: ${APPLY_ROWS}" >&2
  exit 1
fi

force_args=()
if [[ "${FORCE}" == "1" ]]; then
  force_args+=(--force)
fi

cd "${REPO_ROOT}"
python3 scripts/export_rankstage_l2_apply_reordered_candidate_roots.py \
  --apply-rows "${APPLY_ROWS}" \
  --output-root "${OUTPUT_ROOT}" \
  --run-name "${RUN_NAME}" \
  --sidecar-mode "${SIDECAR_MODE}" \
  "${force_args[@]}"
