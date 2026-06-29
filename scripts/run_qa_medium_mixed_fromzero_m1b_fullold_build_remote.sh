#!/usr/bin/env bash
set -Eeuo pipefail

# Build M1b data by preserving the full original Qa train/dev roots and adding
# all leakage-safe medium source-doc rows from the completed M1 data build.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
M1_DATA_ROOT="${M1_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1-v1}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1}"
SEED="${SEED:-42625}"
FORCE="${FORCE:-0}"

SESSION="${SESSION:-ii42_qa_medium_mixed_fromzero_m1b_fullold_build_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${RUN_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${RUN_ROOT}/m1b_fullold_build_summary.json'"; then
    echo "completed output exists: ${RUN_ROOT}/m1b_fullold_build_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_merge_full_old_new_candidate_roots.py" \
  "${QA_DATA_ROOT}/qa_train_root_v2/candidate_rows.jsonl" \
  "${QA_DATA_ROOT}/qa_dev_proxy_v2/candidate_rows.jsonl" \
  "${M1_DATA_ROOT}/combined/data/qa_train_medium_source_doc/candidate_rows.jsonl" \
  "${M1_DATA_ROOT}/combined/data/qa_dev_medium_source_doc/candidate_rows.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  RUNS_ROOT="${RUNS_ROOT}" \
  QA_DATA_ROOT="${QA_DATA_ROOT}" \
  M1_DATA_ROOT="${M1_DATA_ROOT}" \
  RUN_ROOT="${RUN_ROOT}" \
  SEED="${SEED}" \
  FORCE="${FORCE}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M1b full-old+new data build start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "run_root=${RUN_ROOT}"
echo "qa_data_root=${QA_DATA_ROOT}"
echo "m1_data_root=${M1_DATA_ROOT}"
echo "seed=${SEED}"

mkdir -p "${RUN_ROOT}"
cat >"${RUN_ROOT}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF
# QA M1b Full-Old Plus New Data

This directory contains generated training data for the II-42 QA M1b
full-old + new from-zero experiment. It preserves the full original Qa
train/dev roots and adds leakage-safe medium source-doc candidate rows.

Do not delete while dependent training runs, evaluations, reports, or
promotion decisions are active.
EOF

TRAIN_ROOT="${RUN_ROOT}/data/full_old_plus_new/train"
DEV_ROOT="${RUN_ROOT}/data/full_old_plus_new/dev"

python3 "${REPO_ROOT}/scripts/research_sae_qa_merge_full_old_new_candidate_roots.py" \
  --old-root "${QA_DATA_ROOT}/qa_train_root_v2" \
  --new-root "${M1_DATA_ROOT}/combined/data/qa_train_medium_source_doc" \
  --output-root "${TRAIN_ROOT}" \
  --split train \
  --seed "${SEED}" \
  --old-source-prefix "qa_full_old" \
  --new-source-prefix "medium_new" \
  --note "M1b train: full Qa1 train_root_v2 plus all leakage-safe medium source-doc train rows"

python3 "${REPO_ROOT}/scripts/research_sae_qa_merge_full_old_new_candidate_roots.py" \
  --old-root "${QA_DATA_ROOT}/qa_dev_proxy_v2" \
  --new-root "${M1_DATA_ROOT}/combined/data/qa_dev_medium_source_doc" \
  --output-root "${DEV_ROOT}" \
  --split dev \
  --seed "$((SEED + 1))" \
  --old-source-prefix "qa_full_old" \
  --new-source-prefix "medium_new" \
  --note "M1b dev: full Qa dev proxy plus all leakage-safe medium source-doc dev rows"

python3 - <<'PY'
import json
import os
from pathlib import Path

run = Path(os.environ['RUN_ROOT'])

def read(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

train = read(run / 'data' / 'full_old_plus_new' / 'train' / 'full_old_new_summary.json')
dev = read(run / 'data' / 'full_old_plus_new' / 'dev' / 'full_old_new_summary.json')
payload = {
    'run_root': str(run),
    'train_root': str(run / 'data' / 'full_old_plus_new' / 'train'),
    'dev_root': str(run / 'data' / 'full_old_plus_new' / 'dev'),
    'qa_data_root': os.environ['QA_DATA_ROOT'],
    'm1_data_root': os.environ['M1_DATA_ROOT'],
    'seed': int(os.environ['SEED']),
    'train': train,
    'dev': dev,
    'coverage_vs_qa1': {
        'qa1_rows': train['old_rows'],
        'm1b_rows': train['rows'],
        'm1b_rows_over_qa1_rows': train['rows'] / train['old_rows'],
        'qa1_steps': 3000,
        'same_per_row_exposure_steps_estimate': round(3000 * train['rows'] / train['old_rows']),
    },
}
(run / 'm1b_fullold_build_summary.json').write_text(
    json.dumps(payload, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({
    'summary': str(run / 'm1b_fullold_build_summary.json'),
    'train_rows': train['rows'],
    'dev_rows': dev['rows'],
    'same_per_row_exposure_steps_estimate': payload['coverage_vs_qa1']['same_per_row_exposure_steps_estimate'],
}, sort_keys=True))
PY

echo "==== QA M1b full-old+new data build done $(date -Is) ===="
echo "summary=${RUN_ROOT}/m1b_fullold_build_summary.json"
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' RUNS_ROOT='${RUNS_ROOT}' \
QA_DATA_ROOT='${QA_DATA_ROOT}' M1_DATA_ROOT='${M1_DATA_ROOT}' RUN_ROOT='${RUN_ROOT}' \
SEED='${SEED}' FORCE='${FORCE}' SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "run_root=${RUN_ROOT}"
REMOTE
