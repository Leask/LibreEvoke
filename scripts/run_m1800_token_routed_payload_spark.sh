#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
M1610_ROOT="${M1610_ROOT:-/home/huoju/leask/runs/ii42-m1610-retrieval-source-v1}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1800-token-routed-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1800a-token-routed-payload-seed1800}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
DEFAULT_DATA_ROOT="/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1"
DEFAULT_DATA_ROOT+="/data/en-msmarco"
VALIDATION_DATA="${VALIDATION_DATA:-${DEFAULT_DATA_ROOT}/validation.jsonl}"
DENSE_CACHE="${DENSE_CACHE:-${M1610_ROOT}/cache/bge-msmarco1k-v1/validation.npz}"
TOKEN_CACHE="${TOKEN_CACHE:-${M1610_ROOT}/cache/bge-token-msmarco1k-v1/validation.npz}"
CHECKPOINT_ROOT="${M1610_ROOT}/runs/m1610b-s2-capacity8192-seed1611"
ROUTER_CHECKPOINT="${ROUTER_CHECKPOINT:-${CHECKPOINT_ROOT}/checkpoint-initial.pt}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1800_token_routed_payload.py"
    "${SOURCE_DIR}/scripts/train_m1610_contextual_token_source.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_discrete_posting.py"
    "${DENSE_CACHE}"
    "${TOKEN_CACHE}"
    "${VALIDATION_DATA}"
    "${ROUTER_CHECKPOINT}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1800A input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1800A output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/audit_m1800_token_routed_payload.py \
        --dense-cache "${DENSE_CACHE}" \
        --token-cache "${TOKEN_CACHE}" \
        --validation-data "${VALIDATION_DATA}" \
        --router-checkpoint "${ROUTER_CHECKPOINT}" \
        --output-dir "${OUTPUT_DIR}" \
        --seed "${SEED:-1800}" \
        --query-route-topk "${QUERY_ROUTE_TOPK:-1,2,4}" \
        --document-route-topk "${DOCUMENT_ROUTE_TOPK:-1,2}" \
        --read-budgets "${READ_BUDGETS:-0.15,0.50,1.00}" \
        --projection-dims "${PROJECTION_DIMS:-768,128,64}" \
        --query-batch-size "${QUERY_BATCH_SIZE:-16}" \
        --document-batch-size "${DOCUMENT_BATCH_SIZE:-32}" \
        --maxsim-document-batch-size \
            "${MAXSIM_DOCUMENT_BATCH_SIZE:-256}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
