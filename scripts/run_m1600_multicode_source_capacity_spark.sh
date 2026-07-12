#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1600-balanced-discrete-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
CACHE_DIR="${CACHE_DIR:-${RUN_ROOT}/cache/bge-msmarco4k-v1}"
RUN_NAME="${RUN_NAME:-m1600a-s1b-multicode-capacity-seed1601}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1600_multicode_source_capacity.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_discrete_posting.py"
    "${CACHE_DIR}/train.npz"
    "${CACHE_DIR}/validation.npz"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1600 capacity input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1600 output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/audit_m1600_multicode_source_capacity.py \
        --train-cache "${CACHE_DIR}/train.npz" \
        --validation-cache "${CACHE_DIR}/validation.npz" \
        --output-dir "${OUTPUT_DIR}" \
        --seed "${SEED:-1601}" \
        --groups "${POSTING_GROUPS:-8}" \
        --keys-per-group "${KEYS_PER_GROUP:-512}" \
        --adapter-rank "${ADAPTER_RANK:-32}" \
        --kmeans-samples "${KMEANS_SAMPLES:-20000}" \
        --kmeans-steps "${KMEANS_STEPS:-10}" \
        --query-policies "${QUERY_POLICIES:-6x1,8x1,8x2,8x4,8x8}" \
        --document-probes "${DOCUMENT_PROBES:-1,2}" \
        --oracle-read-budgets "${ORACLE_READ_BUDGETS:-0.075,0.15,0.30}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/codebook-initial.pt"
test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
