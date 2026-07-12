#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1630-exact-sparse-engine-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
CACHE_DIR="${CACHE_DIR:-${RUN_ROOT}/cache}"
RUN_NAME="${RUN_NAME:-m1630a-fiqa-block64-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
DEFAULT_MODEL_ROOT='/home/huoju/leask/hf_cache/hub/models--BAAI--bge-base-en-v1.5'
DEFAULT_MODEL_SNAPSHOT='a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'
MODEL_PATH="${MODEL_PATH:-${DEFAULT_MODEL_ROOT}/snapshots/${DEFAULT_MODEL_SNAPSHOT}}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/data/psql_bm25s_sae_beir15_shared}"
REFERENCE_ROOT="${REFERENCE_ROOT:-/home/huoju/leask/runs/ii42-m1520-ursi-v1/references}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/research_sae_m1630_exact_signed_block_engine.py"
    "${MODEL_PATH}/config.json"
    "${DATA_ROOT}/fiqa/documents.jsonl"
    "${REFERENCE_ROOT}/fiqa/quality_qrels.json"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1630 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1630 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/research_sae_m1630_exact_signed_block_engine.py \
        --model-path "${MODEL_PATH}" \
        --data-root "${DATA_ROOT}" \
        --reference-root "${REFERENCE_ROOT}" \
        --cache-dir "${CACHE_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --datasets "${DATASETS:-fiqa}" \
        --document-active "${DOCUMENT_ACTIVE:-128}" \
        --query-active "${QUERY_ACTIVE:-128}" \
        --sketch-dims "${SKETCH_DIMS:-256}" \
        --block-size "${BLOCK_SIZE:-64}" \
        --document-order "${DOCUMENT_ORDER:-source}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1630}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
