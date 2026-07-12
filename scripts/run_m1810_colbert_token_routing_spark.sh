#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1800-token-routed-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1810a-colbert-token-routing-seed1810}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
CACHE_DIR="${CACHE_DIR:-${RUN_ROOT}/cache/colbert-msmarco1k-v1}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
MODEL_PATH="${MODEL_PATH:-${RUN_ROOT}/models/colbertv2.0}"
DEFAULT_DATA_ROOT="/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1"
DEFAULT_DATA_ROOT+="/data/en-msmarco"
TRAIN_DATA="${TRAIN_DATA:-${DEFAULT_DATA_ROOT}/train.jsonl}"
VALIDATION_DATA="${VALIDATION_DATA:-${DEFAULT_DATA_ROOT}/validation.jsonl}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1810_colbert_token_routing.py"
    "${SOURCE_DIR}/scripts/audit_m1800_token_routed_payload.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
    "${TRAIN_DATA}"
    "${VALIDATION_DATA}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1810 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1810 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/audit_m1810_colbert_token_routing.py \
        --model-path "${MODEL_PATH}" \
        --train-data "${TRAIN_DATA}" \
        --validation-data "${VALIDATION_DATA}" \
        --cache-dir "${CACHE_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --seed "${SEED:-1810}" \
        --keys "${ROUTER_KEYS:-4096}" \
        --kmeans-samples "${KMEANS_SAMPLES:-50000}" \
        --kmeans-steps "${KMEANS_STEPS:-5}" \
        --query-route-topk "${QUERY_ROUTE_TOPK:-1,2,4,8,16}" \
        --document-route-topk "${DOCUMENT_ROUTE_TOPK:-1,2}" \
        --read-budgets "${READ_BUDGETS:-1,2,4,8}" \
        --projection-dims "${PROJECTION_DIMS:-128,64}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
