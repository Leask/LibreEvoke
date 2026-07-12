#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1800-token-routed-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1811a-citadel-learned-routing-seed1811}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
CACHE_DIR="${CACHE_DIR:-${RUN_ROOT}/cache/citadel-msmarco250-v1}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
CITADEL_ROOT="${CITADEL_ROOT:-${RUN_ROOT}/external-models/citadel}"
CHECKPOINT="${CHECKPOINT:-${CITADEL_ROOT}/checkpoint_best.ckpt}"
PYTHON_TARGET="${PYTHON_TARGET:-${CITADEL_ROOT}/python}"
HF_HOME="${HF_HOME:-${CITADEL_ROOT}/huggingface}"
DEFAULT_DATA_ROOT="/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1"
DEFAULT_DATA_ROOT+="/data/en-msmarco"
VALIDATION_DATA="${VALIDATION_DATA:-${DEFAULT_DATA_ROOT}/validation.jsonl}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1811_citadel_learned_routing.py"
    "${SOURCE_DIR}/scripts/audit_m1800_token_routed_payload.py"
    "${CHECKPOINT}"
    "${PYTHON_TARGET}/omegaconf/__init__.py"
    "${VALIDATION_DATA}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1811 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1811 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}" "${HF_HOME}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -e "HF_HOME=${HF_HOME}" \
    -e "PYTHONPATH=${PYTHON_TARGET}:${SOURCE_DIR}/scripts" \
    -w "${SOURCE_DIR}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/audit_m1811_citadel_learned_routing.py \
        --checkpoint "${CHECKPOINT}" \
        --validation-data "${VALIDATION_DATA}" \
        --cache-dir "${CACHE_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --seed "${SEED:-1811}" \
        --query-route-topk "${QUERY_ROUTE_TOPK:-1,2}" \
        --document-route-topk "${DOCUMENT_ROUTE_TOPK:-1,2,5}" \
        --pruning-thresholds "${PRUNING_THRESHOLDS:-0,0.5,0.9}" \
        --read-budgets "${READ_BUDGETS:-1,2,4,8,16}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
