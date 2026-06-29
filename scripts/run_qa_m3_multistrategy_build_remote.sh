#!/usr/bin/env bash
set -Eeuo pipefail

# Build weighted M3 train roots on the remote host.
# Derived roots preserve all candidate rows and only change row_weight.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
M2_DATA_ROOT="${M2_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1}"
M3_DATA_ROOT="${M3_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-m3-multistrategy-v1}"
INPUT_TRAIN_ROOT="${INPUT_TRAIN_ROOT:-${M2_DATA_ROOT}/data/m2_large/train}"
M3A_TRAIN_ROOT="${M3A_TRAIN_ROOT:-${M3_DATA_ROOT}/data/m3a_targeted_replay/train_weighted}"
M3D_TRAIN_ROOT="${M3D_TRAIN_ROOT:-${M3_DATA_ROOT}/data/m3d_familybalanced/train_weighted}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" \
  REPO_ROOT="${REPO_ROOT}" \
  M3_DATA_ROOT="${M3_DATA_ROOT}" \
  INPUT_TRAIN_ROOT="${INPUT_TRAIN_ROOT}" \
  M3A_TRAIN_ROOT="${M3A_TRAIN_ROOT}" \
  M3D_TRAIN_ROOT="${M3D_TRAIN_ROOT}" \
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

mkdir -p "${M3_DATA_ROOT}/data"
OVERWRITE_ARGS=()
if [[ "${FORCE}" == "1" ]]; then
  OVERWRITE_ARGS=(--overwrite)
fi

build_root() {
  local label="$1"
  local output_root="$2"
  shift 2

  if [[ -s "${output_root}/m433_weighted_candidate_rows_summary.json" && "${FORCE}" != "1" ]]; then
    echo "completed weighted root exists: ${label} ${output_root}"
    return
  fi

  echo "build weighted root: ${label}"
  python3 "${REPO_ROOT}/scripts/research_sae_m433_make_weighted_rows.py" \
    --input-root "${INPUT_TRAIN_ROOT}" \
    --output-root "${output_root}" \
    --sidecars symlink \
    "$@" \
    "${OVERWRITE_ARGS[@]}"

  python3 - "${output_root}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
payload = json.loads((root / 'm433_weighted_candidate_rows_summary.json').read_text())
print(json.dumps({
    'output_root': str(root),
    'rows': payload['rows'],
    'changed_rows': payload['changed_rows'],
    'total_weight_before': payload['total_weight_before'],
    'total_weight_after': payload['total_weight_after'],
    'dataset_scales': payload['dataset_scales'],
    'component_scales': payload['component_scales'],
}, indent=2, sort_keys=True))
PY
}

build_root \
  "m3a_targeted_replay" \
  "${M3A_TRAIN_ROOT}" \
  --component-scale old=1.10 \
  --component-scale new=0.70 \
  --dataset-scale scidocs=4.0 \
  --dataset-scale scifact=1.5 \
  --dataset-scale hotpotqa=1.30

build_root \
  "m3d_familybalanced" \
  "${M3D_TRAIN_ROOT}" \
  --component-scale old=1.00 \
  --component-scale new=0.85 \
  --dataset-scale scidocs=4.0 \
  --dataset-scale scifact=1.50 \
  --dataset-scale hotpotqa=1.15 \
  --dataset-scale climate-fever=0.60 \
  --dataset-scale cqadupstack=0.80 \
  --dataset-scale nq=0.80 \
  --dataset-scale fiqa=0.75 \
  --dataset-scale nfcorpus=0.85 \
  --dataset-scale trec-covid=0.70

cat >"${M3_DATA_ROOT}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF
# QA M3 Multi-Strategy Training Data

This directory contains derived training data for II-42 QA M3 probes. The
weighted roots preserve M2 large candidate rows and change row_weight only.

- Input train root: ${INPUT_TRAIN_ROOT}
- M3a targeted replay root: ${M3A_TRAIN_ROOT}
- M3d family-balanced root: ${M3D_TRAIN_ROOT}

Do not delete unless dependent training runs, evals, reports, and promotion
decisions are retired or regenerated.
EOF

echo "m3 weighted data ready: ${M3_DATA_ROOT}"
REMOTE
