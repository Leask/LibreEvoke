#!/usr/bin/env bash
set -Eeuo pipefail

# Build a weighted M2a no-harm repair train root on the remote host.
# This is a cheap derived root: candidate rows are preserved and only row_weight
# changes. Sidecar documents/queries/qrels are symlinked from the M2 train root.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
M2_DATA_ROOT="${M2_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1}"
M2A_DATA_ROOT="${M2A_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m2a-noharm-repair-v1}"
INPUT_TRAIN_ROOT="${INPUT_TRAIN_ROOT:-${M2_DATA_ROOT}/data/m2_large/train}"
OUTPUT_TRAIN_ROOT="${OUTPUT_TRAIN_ROOT:-${M2A_DATA_ROOT}/data/m2a_noharm_repair/train_weighted}"

OLD_COMPONENT_SCALE="${OLD_COMPONENT_SCALE:-1.10}"
NEW_COMPONENT_SCALE="${NEW_COMPONENT_SCALE:-0.75}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" \
  REPO_ROOT="${REPO_ROOT}" \
  M2A_DATA_ROOT="${M2A_DATA_ROOT}" \
  INPUT_TRAIN_ROOT="${INPUT_TRAIN_ROOT}" \
  OUTPUT_TRAIN_ROOT="${OUTPUT_TRAIN_ROOT}" \
  OLD_COMPONENT_SCALE="${OLD_COMPONENT_SCALE}" \
  NEW_COMPONENT_SCALE="${NEW_COMPONENT_SCALE}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

for path in \
  "${REPO_ROOT}/scripts/research_sae_m433_make_weighted_rows.py" \
  "${INPUT_TRAIN_ROOT}/candidate_rows.jsonl" \
  "${INPUT_TRAIN_ROOT}/documents.jsonl" \
  "${INPUT_TRAIN_ROOT}/queries.jsonl"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

mkdir -p "${M2A_DATA_ROOT}" "$(dirname "${OUTPUT_TRAIN_ROOT}")"
if [[ -s "${OUTPUT_TRAIN_ROOT}/m433_weighted_candidate_rows_summary.json" && "${FORCE}" != "1" ]]; then
  echo "completed weighted root exists: ${OUTPUT_TRAIN_ROOT}"
  exit 0
fi

OVERWRITE_ARGS=()
if [[ "${FORCE}" == "1" ]]; then
  OVERWRITE_ARGS=(--overwrite)
fi

python3 "${REPO_ROOT}/scripts/research_sae_m433_make_weighted_rows.py" \
  --input-root "${INPUT_TRAIN_ROOT}" \
  --output-root "${OUTPUT_TRAIN_ROOT}" \
  --component-scale "old=${OLD_COMPONENT_SCALE}" \
  --component-scale "new=${NEW_COMPONENT_SCALE}" \
  --sidecars symlink \
  "${OVERWRITE_ARGS[@]}"

cat >"${M2A_DATA_ROOT}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF
# QA M2a No-Harm Repair Training Data

This directory contains derived training data for the II-42 QA M2a no-harm
repair probe. It preserves the M2 candidate rows and changes row_weight only.

- Input train root: ${INPUT_TRAIN_ROOT}
- Weighted train root: ${OUTPUT_TRAIN_ROOT}
- old component scale: ${OLD_COMPONENT_SCALE}
- new component scale: ${NEW_COMPONENT_SCALE}

Do not delete unless dependent training runs, evals, reports, and promotion
decisions are retired or regenerated.
EOF

python3 - <<'PY'
import json
import os
from pathlib import Path

summary = Path(os.environ['OUTPUT_TRAIN_ROOT']) / 'm433_weighted_candidate_rows_summary.json'
payload = json.loads(summary.read_text(encoding='utf-8'))
print(json.dumps({
    'output_root': os.environ['OUTPUT_TRAIN_ROOT'],
    'rows': payload['rows'],
    'changed_rows': payload['changed_rows'],
    'total_weight_before': payload['total_weight_before'],
    'total_weight_after': payload['total_weight_after'],
    'component_scales': payload['component_scales'],
    'components': payload['components'],
}, indent=2, sort_keys=True))
PY
REMOTE
