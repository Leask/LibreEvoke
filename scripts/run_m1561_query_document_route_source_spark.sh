#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1561-query-document-route-source-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1561a-nfcorpus-query-bipartite-smoke-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/data/psql_bm25s_sae_beir15_shared}"
REFERENCE_ROOT="${REFERENCE_ROOT:-/home/huoju/leask/runs/ii42-m1520-ursi-v1/references}"
M1542_SUMMARY="${M1542_SUMMARY:-/home/huoju/leask/runs/ii42-m1542-corpus-route-posting-v1/runs/m1542a-exact-canary-v1/summary.json}"
HF_HOME="${HF_HOME:-/home/huoju/leask/hf_cache}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"
DATASETS="${DATASETS:-nfcorpus}"

required=(
    "${SOURCE_DIR}/scripts/research_sae_m1561_query_document_route_source.py"
    "${SOURCE_DIR}/scripts/research_sae_m1560_dense_neighborhood_posting.py"
    "${SOURCE_DIR}/scripts/research_sae_m1542_corpus_route_posting_capacity.py"
    "${SOURCE_DIR}/scripts/research_sae_m1541_pooled_dense_posting_capacity.py"
    "${MODEL_PATH}/config.json"
    "${DATA_ROOT}/nfcorpus/documents.jsonl"
    "${DATA_ROOT}/nfcorpus/queries.jsonl"
    "${REFERENCE_ROOT}/nfcorpus/quality_qrels.json"
    "${M1542_SUMMARY}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1561 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1561 container venv: %s\n' "${VENV}" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1561 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    -e HF_HOME="${HF_HOME}" \
    -e TOKENIZERS_PARALLELISM=false \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/research_sae_m1561_query_document_route_source.py \
        --model-path "${MODEL_PATH}" \
        --data-root "${DATA_ROOT}" \
        --reference-root "${REFERENCE_ROOT}" \
        --m1542-summary "${M1542_SUMMARY}" \
        --output-dir "${OUTPUT_DIR}" \
        --datasets "${DATASETS}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1561}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
