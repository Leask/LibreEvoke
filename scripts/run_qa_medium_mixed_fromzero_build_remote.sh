#!/usr/bin/env bash
set -Eeuo pipefail

# Build a medium QA from-zero mixed data root from leakage-safe source-doc rows
# plus replay from the original Qa train/dev roots. This is CPU/I/O heavy and
# runs in a detached tmux session on the remote host.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1-v1}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-${RUNS_ROOT}/m150-beir-full-pplx}"
BEIR_ROOT="${BEIR_ROOT:-${REMOTE_ROOT}/data/beir_official}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
DATASETS="${DATASETS:-trec-covid scidocs cqadupstack nq}"
DATASETS_CSV="${DATASETS// /,}"

MAX_TRAIN_QUERIES_PER_DATASET="${MAX_TRAIN_QUERIES_PER_DATASET:-6000}"
MAX_DEV_QUERIES_PER_DATASET="${MAX_DEV_QUERIES_PER_DATASET:-1500}"
CANDIDATE_K="${CANDIDATE_K:-160}"
OLD_ROWS_PER_NEW="${OLD_ROWS_PER_NEW:-4}"
SEED="${SEED:-42625}"
FORCE="${FORCE:-0}"

SESSION="${SESSION:-ii42_qa_medium_mixed_fromzero_build_v1}"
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
  if ssh "${REMOTE_HOST}" "test -s '${RUN_ROOT}/medium_mixed_build_summary.json'"; then
    echo "completed output exists: ${RUN_ROOT}/medium_mixed_build_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_prepare_leakage_safe_missing_family_splits.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_build_source_doc_candidate_rows.py" \
  "${REPO_ROOT}/scripts/research_sae_merge_candidate_rows.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_mix_replay_candidate_roots.py" \
  "${QA_DATA_ROOT}/qa_train_root_v2/candidate_rows.jsonl" \
  "${QA_DATA_ROOT}/qa_dev_proxy_v2/candidate_rows.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

for dataset in ${DATASETS}; do
  for name in documents.jsonl queries.jsonl .materialized_done; do
    path="${MATERIALIZED_ROOT}/${dataset}/${name}"
    if ! ssh "${REMOTE_HOST}" "test -s '${path}' -o -e '${path}'"; then
      echo "missing materialized input: ${path}" >&2
      exit 1
    fi
  done
done

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  RUNS_ROOT="${RUNS_ROOT}" \
  RUN_ROOT="${RUN_ROOT}" \
  MATERIALIZED_ROOT="${MATERIALIZED_ROOT}" \
  BEIR_ROOT="${BEIR_ROOT}" \
  QA_DATA_ROOT="${QA_DATA_ROOT}" \
  DATASETS_CSV="${DATASETS_CSV}" \
  MAX_TRAIN_QUERIES_PER_DATASET="${MAX_TRAIN_QUERIES_PER_DATASET}" \
  MAX_DEV_QUERIES_PER_DATASET="${MAX_DEV_QUERIES_PER_DATASET}" \
  CANDIDATE_K="${CANDIDATE_K}" \
  OLD_ROWS_PER_NEW="${OLD_ROWS_PER_NEW}" \
  SEED="${SEED}" \
  FORCE="${FORCE}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail
DATASETS="${DATASETS_CSV//,/ }"

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA medium mixed from-zero data build start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "run_root=${RUN_ROOT}"
echo "materialized_root=${MATERIALIZED_ROOT}"
echo "beir_root=${BEIR_ROOT}"
echo "qa_data_root=${QA_DATA_ROOT}"
echo "datasets=${DATASETS}"
echo "max_train_queries_per_dataset=${MAX_TRAIN_QUERIES_PER_DATASET}"
echo "max_dev_queries_per_dataset=${MAX_DEV_QUERIES_PER_DATASET}"
echo "candidate_k=${CANDIDATE_K}"
echo "old_rows_per_new=${OLD_ROWS_PER_NEW}"
echo "seed=${SEED}"

mkdir -p "${RUN_ROOT}"
cat >"${RUN_ROOT}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF
# QA Medium Mixed From-Zero Data

This directory contains generated training data for the II-42 QA medium mixed
from-zero experiment. It combines leakage-safe synthetic query/source-doc
candidate rows with replay from the original Qa train/dev roots.

Do not delete while dependent training runs, evaluations, reports, or manifests
are active.
EOF

SAFE_ROOT="${RUN_ROOT}/safe_source"
python3 "${REPO_ROOT}/scripts/research_sae_qa_prepare_leakage_safe_missing_family_splits.py" \
  --materialized-root "${MATERIALIZED_ROOT}" \
  --beir-root "${BEIR_ROOT}" \
  --output-root "${SAFE_ROOT}" \
  --datasets ${DATASETS} \
  --max-train-queries-per-dataset "${MAX_TRAIN_QUERIES_PER_DATASET}" \
  --max-dev-queries-per-dataset "${MAX_DEV_QUERIES_PER_DATASET}" \
  --seed "${SEED}"

for dataset in ${DATASETS}; do
  for split in train dev; do
    python3 "${REPO_ROOT}/scripts/research_sae_qa_build_source_doc_candidate_rows.py" \
      --split-root "${SAFE_ROOT}/splits/${dataset}/${split}" \
      --negative-root "${SAFE_ROOT}/splits/${dataset}/train" \
      --negative-root "${SAFE_ROOT}/splits/${dataset}/dev" \
      --output-root "${RUN_ROOT}/candidate_roots/${dataset}/${split}" \
      --dataset "${dataset}" \
      --split "${split}" \
      --candidate-k "${CANDIDATE_K}" \
      --seed "${SEED}"
  done
done

TRAIN_MERGE_ARGS=()
DEV_MERGE_ARGS=()
for dataset in ${DATASETS}; do
  TRAIN_MERGE_ARGS+=(--input-root "${RUN_ROOT}/candidate_roots/${dataset}/train")
  DEV_MERGE_ARGS+=(--input-root "${RUN_ROOT}/candidate_roots/${dataset}/dev")
done

NEW_TRAIN_ROOT="${RUN_ROOT}/combined/data/qa_train_medium_source_doc"
NEW_DEV_ROOT="${RUN_ROOT}/combined/data/qa_dev_medium_source_doc"
python3 "${REPO_ROOT}/scripts/research_sae_merge_candidate_rows.py" \
  "${TRAIN_MERGE_ARGS[@]}" \
  --output-root "${NEW_TRAIN_ROOT}" \
  --corpus-root "${RUN_ROOT}/candidate_roots/trec-covid/train" \
  --source-prefix "qa_medium_new:train" \
  --split train \
  --write-filtered-corpus
python3 "${REPO_ROOT}/scripts/research_sae_merge_candidate_rows.py" \
  "${DEV_MERGE_ARGS[@]}" \
  --output-root "${NEW_DEV_ROOT}" \
  --corpus-root "${RUN_ROOT}/candidate_roots/trec-covid/dev" \
  --source-prefix "qa_medium_new:dev" \
  --split dev \
  --write-filtered-corpus

MIX_TRAIN_ROOT="${RUN_ROOT}/data/old4/train"
MIX_DEV_ROOT="${RUN_ROOT}/data/old4/dev"
python3 "${REPO_ROOT}/scripts/research_sae_qa_mix_replay_candidate_roots.py" \
  --new-root "${NEW_TRAIN_ROOT}" \
  --old-root "${QA_DATA_ROOT}/qa_train_root_v2" \
  --output-root "${MIX_TRAIN_ROOT}" \
  --old-rows-per-new "${OLD_ROWS_PER_NEW}" \
  --split train \
  --seed "${SEED}" \
  --new-source-prefix "medium_new" \
  --old-source-prefix "qa_replay" \
  --note "M1 medium source-doc from-zero train mix: leakage-safe new rows plus old Qa replay"
python3 "${REPO_ROOT}/scripts/research_sae_qa_mix_replay_candidate_roots.py" \
  --new-root "${NEW_DEV_ROOT}" \
  --old-root "${QA_DATA_ROOT}/qa_dev_proxy_v2" \
  --output-root "${MIX_DEV_ROOT}" \
  --old-rows-per-new "${OLD_ROWS_PER_NEW}" \
  --split dev \
  --seed "$((SEED + 1))" \
  --new-source-prefix "medium_new" \
  --old-source-prefix "qa_replay" \
  --note "M1 medium source-doc from-zero dev mix: leakage-safe new rows plus old Qa replay"

python3 - <<'PY'
import json
import os
from pathlib import Path

run = Path(os.environ['RUN_ROOT'])
datasets = os.environ['DATASETS'].split()

def read(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

payload = {
    'run_root': str(run),
    'datasets': datasets,
    'safe_split_summary': str(run / 'safe_source' / 'leakage_safe_split_summary.json'),
    'new_train_root': str(run / 'combined' / 'data' / 'qa_train_medium_source_doc'),
    'new_dev_root': str(run / 'combined' / 'data' / 'qa_dev_medium_source_doc'),
    'mix_train_root': str(run / 'data' / 'old4' / 'train'),
    'mix_dev_root': str(run / 'data' / 'old4' / 'dev'),
    'candidate_k': int(os.environ['CANDIDATE_K']),
    'old_rows_per_new': float(os.environ['OLD_ROWS_PER_NEW']),
    'seed': int(os.environ['SEED']),
    'candidate_roots': {},
    'merged': {
        'new_train': read(run / 'combined' / 'data' / 'qa_train_medium_source_doc' / 'm130_candidate_rows_summary.json'),
        'new_dev': read(run / 'combined' / 'data' / 'qa_dev_medium_source_doc' / 'm130_candidate_rows_summary.json'),
    },
    'mixed': {
        'train': read(run / 'data' / 'old4' / 'train' / 'mix_replay_summary.json'),
        'dev': read(run / 'data' / 'old4' / 'dev' / 'mix_replay_summary.json'),
    },
}
for dataset in datasets:
    payload['candidate_roots'][dataset] = {}
    for split in ('train', 'dev'):
        payload['candidate_roots'][dataset][split] = read(
            run / 'candidate_roots' / dataset / split / 'source_doc_candidate_rows_summary.json'
        )
(run / 'medium_mixed_build_summary.json').write_text(
    json.dumps(payload, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps(payload['mixed'], sort_keys=True))
PY

echo "==== QA medium mixed from-zero data build done $(date -Is) ===="
echo "summary=${RUN_ROOT}/medium_mixed_build_summary.json"
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' RUNS_ROOT='${RUNS_ROOT}' \
RUN_ROOT='${RUN_ROOT}' MATERIALIZED_ROOT='${MATERIALIZED_ROOT}' BEIR_ROOT='${BEIR_ROOT}' \
QA_DATA_ROOT='${QA_DATA_ROOT}' DATASETS='${DATASETS}' \
MAX_TRAIN_QUERIES_PER_DATASET='${MAX_TRAIN_QUERIES_PER_DATASET}' \
MAX_DEV_QUERIES_PER_DATASET='${MAX_DEV_QUERIES_PER_DATASET}' \
CANDIDATE_K='${CANDIDATE_K}' OLD_ROWS_PER_NEW='${OLD_ROWS_PER_NEW}' \
SEED='${SEED}' FORCE='${FORCE}' SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "run_root=${RUN_ROOT}"
REMOTE
