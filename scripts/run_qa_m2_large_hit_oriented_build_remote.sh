#!/usr/bin/env bash
set -Eeuo pipefail

# Build QA M2 large merged data for hit-oriented training.
# This is CPU/I/O heavy and runs in a detached tmux session on the remote host.
# It does not start model training.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-${RUNS_ROOT}/m150-beir-full-pplx}"
BEIR_ROOT="${BEIR_ROOT:-${REMOTE_ROOT}/data/beir_official}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
DATASETS="${DATASETS:-arguana climate-fever cqadupstack nq scidocs trec-covid}"

MAX_TRAIN_QUERIES_PER_DATASET="${MAX_TRAIN_QUERIES_PER_DATASET:-6000}"
MAX_DEV_QUERIES_PER_DATASET="${MAX_DEV_QUERIES_PER_DATASET:-1000}"
CANDIDATE_K="${CANDIDATE_K:-160}"
SEED="${SEED:-42625}"
FORCE="${FORCE:-0}"

SESSION="${SESSION:-ii42_qa_m2_large_hit_oriented_build_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

remote_cmd=(
  env
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "RUNS_ROOT=${RUNS_ROOT}"
  "RUN_ROOT=${RUN_ROOT}"
  "MATERIALIZED_ROOT=${MATERIALIZED_ROOT}"
  "BEIR_ROOT=${BEIR_ROOT}"
  "QA_DATA_ROOT=${QA_DATA_ROOT}"
  "DATASETS=${DATASETS}"
  "MAX_TRAIN_QUERIES_PER_DATASET=${MAX_TRAIN_QUERIES_PER_DATASET}"
  "MAX_DEV_QUERIES_PER_DATASET=${MAX_DEV_QUERIES_PER_DATASET}"
  "CANDIDATE_K=${CANDIDATE_K}"
  "SEED=${SEED}"
  "FORCE=${FORCE}"
  "SESSION=${SESSION}"
  "LOG_ROOT=${LOG_ROOT}"
  "LOG_PATH=${LOG_PATH}"
  "HOST_SCRIPT=${HOST_SCRIPT}"
  bash -s
)
printf -v remote_command '%q ' "${remote_cmd[@]}"

ssh "${REMOTE_HOST}" "${remote_command}" <<'REMOTE'
set -Eeuo pipefail

mkdir -p "${LOG_ROOT}" "${RUN_ROOT}"
if tmux has-session -t "${SESSION}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi
if [[ "${FORCE}" != "1" && -s "${RUN_ROOT}/m2_large_build_summary.json" ]]; then
  echo "completed output exists: ${RUN_ROOT}/m2_large_build_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_prepare_leakage_safe_missing_family_splits.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_build_source_doc_candidate_rows.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_build_source_doc_candidate_rows_multi.py" \
  "${REPO_ROOT}/scripts/research_sae_merge_candidate_rows.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_merge_full_old_new_candidate_roots.py" \
  "${QA_DATA_ROOT}/qa_train_root_v2/candidate_rows.jsonl" \
  "${QA_DATA_ROOT}/qa_dev_proxy_v2/candidate_rows.jsonl" \
  "${BEIR_ROOT}/SOURCE_DATA_DO_NOT_DELETE.md"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

for dataset in ${DATASETS}; do
  for name in documents.jsonl queries.jsonl .materialized_done materialized_summary.json; do
    path="${MATERIALIZED_ROOT}/${dataset}/${name}"
    if [[ ! -s "${path}" && ! -e "${path}" ]]; then
      echo "missing materialized input: ${path}" >&2
      exit 1
    fi
  done
done

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M2 large hit-oriented data build start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "run_root=${RUN_ROOT}"
echo "materialized_root=${MATERIALIZED_ROOT}"
echo "beir_root=${BEIR_ROOT}"
echo "qa_data_root=${QA_DATA_ROOT}"
echo "datasets=${DATASETS}"
echo "max_train_queries_per_dataset=${MAX_TRAIN_QUERIES_PER_DATASET}"
echo "max_dev_queries_per_dataset=${MAX_DEV_QUERIES_PER_DATASET}"
echo "candidate_k=${CANDIDATE_K}"
echo "seed=${SEED}"

mkdir -p "${RUN_ROOT}"
cat >"${RUN_ROOT}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF
# QA M2 Large Hit-Oriented Data

This directory contains generated training/evaluation data for II-42 QA M2
large merged hit-oriented experiments.

- Full-old Qa train/dev are preserved as replay roots.
- M2 source-doc rows are capped per dataset to avoid over-dominance by large
  datasets such as climate-fever.
- Root: ${RUN_ROOT}
- Materialized root: ${MATERIALIZED_ROOT}
- Generated/updated: $(date -Is)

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

python3 "${REPO_ROOT}/scripts/research_sae_qa_build_source_doc_candidate_rows_multi.py" \
  --safe-root "${SAFE_ROOT}" \
  --output-base "${RUN_ROOT}/candidate_roots" \
  --datasets ${DATASETS} \
  --splits train dev \
  --candidate-k "${CANDIDATE_K}" \
  --seed "${SEED}" \
  --source-family-prefix "qa_m2_source_doc" \
  --fallback-document-negatives

TRAIN_MERGE_ARGS=()
DEV_MERGE_ARGS=()
for dataset in ${DATASETS}; do
  TRAIN_MERGE_ARGS+=(--input-root "${RUN_ROOT}/candidate_roots/${dataset}/train")
  DEV_MERGE_ARGS+=(--input-root "${RUN_ROOT}/candidate_roots/${dataset}/dev")
done

NEW_TRAIN_ROOT="${RUN_ROOT}/combined/data/qa_train_m2_large_source_doc"
NEW_DEV_ROOT="${RUN_ROOT}/combined/data/qa_dev_m2_large_source_doc"
python3 "${REPO_ROOT}/scripts/research_sae_merge_candidate_rows.py" \
  "${TRAIN_MERGE_ARGS[@]}" \
  --output-root "${NEW_TRAIN_ROOT}" \
  --corpus-root "${RUN_ROOT}/candidate_roots/trec-covid/train" \
  --source-prefix "qa_m2_large_new:train" \
  --split train \
  --write-filtered-corpus
python3 "${REPO_ROOT}/scripts/research_sae_merge_candidate_rows.py" \
  "${DEV_MERGE_ARGS[@]}" \
  --output-root "${NEW_DEV_ROOT}" \
  --corpus-root "${RUN_ROOT}/candidate_roots/trec-covid/dev" \
  --source-prefix "qa_m2_large_new:dev" \
  --split dev \
  --write-filtered-corpus

TRAIN_ROOT="${RUN_ROOT}/data/m2_large/train"
DEV_ROOT="${RUN_ROOT}/data/m2_large/dev"
python3 "${REPO_ROOT}/scripts/research_sae_qa_merge_full_old_new_candidate_roots.py" \
  --old-root "${QA_DATA_ROOT}/qa_train_root_v2" \
  --new-root "${NEW_TRAIN_ROOT}" \
  --output-root "${TRAIN_ROOT}" \
  --split train \
  --seed "${SEED}" \
  --old-source-prefix "qa_full_old" \
  --new-source-prefix "m2_large_new" \
  --note "M2 train: full Qa train_root_v2 plus capped large leakage-safe source-doc rows"
python3 "${REPO_ROOT}/scripts/research_sae_qa_merge_full_old_new_candidate_roots.py" \
  --old-root "${QA_DATA_ROOT}/qa_dev_proxy_v2" \
  --new-root "${NEW_DEV_ROOT}" \
  --output-root "${DEV_ROOT}" \
  --split dev \
  --seed "$((SEED + 1))" \
  --old-source-prefix "qa_full_old" \
  --new-source-prefix "m2_large_new" \
  --note "M2 dev: full Qa dev_proxy_v2 plus capped large leakage-safe source-doc rows"

python3 - <<'PY'
import json
import os
from pathlib import Path

run = Path(os.environ['RUN_ROOT'])
datasets = os.environ['DATASETS'].split()

def read(path):
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)

payload = {
    'run_root': str(run),
    'datasets': datasets,
    'candidate_k': int(os.environ['CANDIDATE_K']),
    'max_train_queries_per_dataset': int(os.environ['MAX_TRAIN_QUERIES_PER_DATASET']),
    'max_dev_queries_per_dataset': int(os.environ['MAX_DEV_QUERIES_PER_DATASET']),
    'seed': int(os.environ['SEED']),
    'safe_split_summary': str(run / 'safe_source' / 'leakage_safe_split_summary.json'),
    'new_train_root': str(run / 'combined' / 'data' / 'qa_train_m2_large_source_doc'),
    'new_dev_root': str(run / 'combined' / 'data' / 'qa_dev_m2_large_source_doc'),
    'train_root': str(run / 'data' / 'm2_large' / 'train'),
    'dev_root': str(run / 'data' / 'm2_large' / 'dev'),
    'materialized_root': os.environ['MATERIALIZED_ROOT'],
    'qa_data_root': os.environ['QA_DATA_ROOT'],
    'candidate_roots': {},
    'merged_new': {
        'train': read(run / 'combined' / 'data' / 'qa_train_m2_large_source_doc' / 'm130_candidate_rows_summary.json'),
        'dev': read(run / 'combined' / 'data' / 'qa_dev_m2_large_source_doc' / 'm130_candidate_rows_summary.json'),
    },
    'full_old_plus_new': {
        'train': read(run / 'data' / 'm2_large' / 'train' / 'full_old_new_summary.json'),
        'dev': read(run / 'data' / 'm2_large' / 'dev' / 'full_old_new_summary.json'),
    },
}
for dataset in datasets:
    payload['candidate_roots'][dataset] = {}
    for split in ('train', 'dev'):
        payload['candidate_roots'][dataset][split] = read(
            run / 'candidate_roots' / dataset / split / 'source_doc_candidate_rows_summary.json'
        )
(run / 'm2_large_build_summary.json').write_text(
    json.dumps(payload, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({
    'summary': str(run / 'm2_large_build_summary.json'),
    'new_train_rows': payload['merged_new']['train']['rows'],
    'new_dev_rows': payload['merged_new']['dev']['rows'],
    'train_rows': payload['full_old_plus_new']['train']['rows'],
    'dev_rows': payload['full_old_plus_new']['dev']['rows'],
}, sort_keys=True), flush=True)
PY

echo "==== QA M2 large hit-oriented data build done $(date -Is) ===="
echo "summary=${RUN_ROOT}/m2_large_build_summary.json"
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' RUNS_ROOT='${RUNS_ROOT}' \
RUN_ROOT='${RUN_ROOT}' MATERIALIZED_ROOT='${MATERIALIZED_ROOT}' BEIR_ROOT='${BEIR_ROOT}' \
QA_DATA_ROOT='${QA_DATA_ROOT}' DATASETS='${DATASETS}' \
MAX_TRAIN_QUERIES_PER_DATASET='${MAX_TRAIN_QUERIES_PER_DATASET}' \
MAX_DEV_QUERIES_PER_DATASET='${MAX_DEV_QUERIES_PER_DATASET}' \
CANDIDATE_K='${CANDIDATE_K}' SEED='${SEED}' FORCE='${FORCE}' \
SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "run_root=${RUN_ROOT}"
REMOTE
