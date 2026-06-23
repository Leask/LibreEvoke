#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
PYTHON="${PYTHON:-/home/huoju/venvs/te-cu13/bin/python}"

RUN_NAME="${RUN_NAME:-ii42-mteb-weakshape-realdata-v2}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}_build}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
BEIR_ROOT="${BEIR_ROOT:-${REMOTE_ROOT}/data/beir_official}"

DATASETS="${DATASETS:-hotpotqa fever fiqa nfcorpus scifact msmarco quora}"
SPLITS="${SPLITS:-train dev}"
MAX_QUERIES_PER_DATASET_SPLIT="${MAX_QUERIES_PER_DATASET_SPLIT:-256}"
BACKGROUND_DOCS_PER_DATASET="${BACKGROUND_DOCS_PER_DATASET:-30000}"
MAX_CANDIDATES="${MAX_CANDIDATES:-80}"
BM25_NEGATIVES_PER_QUERY="${BM25_NEGATIVES_PER_QUERY:-56}"
RANDOM_NEGATIVES_PER_QUERY="${RANDOM_NEGATIVES_PER_QUERY:-24}"
MAX_POSITIVES_PER_QUERY="${MAX_POSITIVES_PER_QUERY:-8}"
SEED="${SEED:-130}"
FORCE_SESSION="${FORCE_SESSION:-0}"

mkdir -p "${LOG_ROOT}" "${OUTPUT_ROOT}"

for required_path in \
  "${PYTHON}" \
  "${REPO_ROOT}/scripts/research_sae_beir_weakshape_realdata_root.py" \
  "${BEIR_ROOT}"
do
  if [[ ! -e "${required_path}" ]]; then
    echo "missing required path: ${required_path}" >&2
    exit 1
  fi
done

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  if [[ "${FORCE_SESSION}" != "1" ]]; then
    exit 1
  fi
fi

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

export PYTHONUNBUFFERED=1

REPO_ROOT="${REPO_ROOT}"
PYTHON="${PYTHON}"
BEIR_ROOT="${BEIR_ROOT}"
OUTPUT_ROOT="${OUTPUT_ROOT}"
DATASETS="${DATASETS}"
SPLITS="${SPLITS}"
MAX_QUERIES_PER_DATASET_SPLIT="${MAX_QUERIES_PER_DATASET_SPLIT}"
BACKGROUND_DOCS_PER_DATASET="${BACKGROUND_DOCS_PER_DATASET}"
MAX_CANDIDATES="${MAX_CANDIDATES}"
BM25_NEGATIVES_PER_QUERY="${BM25_NEGATIVES_PER_QUERY}"
RANDOM_NEGATIVES_PER_QUERY="${RANDOM_NEGATIVES_PER_QUERY}"
MAX_POSITIVES_PER_QUERY="${MAX_POSITIVES_PER_QUERY}"
SEED="${SEED}"

cd "\${REPO_ROOT}"

echo "==== weakshape realdata v2 build start \$(date -Is) ===="
echo "output_root=\${OUTPUT_ROOT}"
echo "beir_root=\${BEIR_ROOT}"
echo "datasets=\${DATASETS}"
echo "splits=\${SPLITS}"
echo "max_queries_per_dataset_split=\${MAX_QUERIES_PER_DATASET_SPLIT}"
echo "background_docs_per_dataset=\${BACKGROUND_DOCS_PER_DATASET}"
echo "max_candidates=\${MAX_CANDIDATES}"
echo "bm25_negatives_per_query=\${BM25_NEGATIVES_PER_QUERY}"
echo "random_negatives_per_query=\${RANDOM_NEGATIVES_PER_QUERY}"
echo "max_positives_per_query=\${MAX_POSITIVES_PER_QUERY}"
echo "seed=\${SEED}"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"

"\${PYTHON}" scripts/research_sae_beir_weakshape_realdata_root.py \
  --output-root "\${OUTPUT_ROOT}" \
  --beir-root "\${BEIR_ROOT}" \
  --datasets \${DATASETS} \
  --splits \${SPLITS} \
  --max-queries-per-dataset-split "\${MAX_QUERIES_PER_DATASET_SPLIT}" \
  --background-docs-per-dataset "\${BACKGROUND_DOCS_PER_DATASET}" \
  --max-candidates "\${MAX_CANDIDATES}" \
  --bm25-negatives-per-query "\${BM25_NEGATIVES_PER_QUERY}" \
  --random-negatives-per-query "\${RANDOM_NEGATIVES_PER_QUERY}" \
  --max-positives-per-query "\${MAX_POSITIVES_PER_QUERY}" \
  --seed "\${SEED}"

echo "==== weakshape realdata v2 build done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"

echo "starting tmux session ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' > '${LOG_PATH}' 2>&1"
