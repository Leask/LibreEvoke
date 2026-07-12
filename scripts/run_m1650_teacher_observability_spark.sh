#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1650-sparse-foundation-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1650-s1-teacher-observability-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
DATA="${DATA:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco/train.jsonl}"
DENSE_MODEL_ROOT="/home/huoju/leask/hf_cache/hub/models--BAAI--bge-base-en-v1.5"
DENSE_REVISION="a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
DENSE_MODEL_PATH="${DENSE_MODEL_PATH:-${DENSE_MODEL_ROOT}/snapshots/${DENSE_REVISION}}"
HF_HUB="/home/huoju/leask/hf_cache/hub"
SPARSE_MODEL_KEY="models--opensearch-project--opensearch-neural-sparse-encoding-v2-distill"
SPARSE_MODEL_ROOT="${HF_HUB}/${SPARSE_MODEL_KEY}"
SPARSE_REVISION="269e6638b2c4f648996691f6d751495285d8f330"
SPARSE_MODEL_PATH="${SPARSE_MODEL_PATH:-${SPARSE_MODEL_ROOT}/snapshots/${SPARSE_REVISION}}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1650_teacher_observability.py"
    "${DATA}"
    "${DENSE_MODEL_PATH}/config.json"
    "${DENSE_MODEL_PATH}/model.safetensors"
    "${SPARSE_MODEL_PATH}/config.json"
    "${SPARSE_MODEL_PATH}/model.safetensors"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1650 S1 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1650 output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/audit_m1650_teacher_observability.py \
        --data "${DATA}" \
        --dense-model-path "${DENSE_MODEL_PATH}" \
        --sparse-model-path "${SPARSE_MODEL_PATH}" \
        --output-dir "${OUTPUT_DIR}" \
        --dense-batch-size "${DENSE_BATCH_SIZE:-32}" \
        --sparse-document-batch-size "${SPARSE_DOCUMENT_BATCH_SIZE:-8}" \
        --sparse-query-batch-size "${SPARSE_QUERY_BATCH_SIZE:-32}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/teacher_scores.npz"
