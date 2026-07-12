#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1700-positive-curriculum-v1}
SOURCE_ROOT=${SOURCE_ROOT:-${RUN_ROOT}/source}
VENV=${VENV:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1/venv}
MODEL_ROOT=${MODEL_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1/models}
RUN_NAME=${RUN_NAME:-m1700-positive-pair-memory-canary-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}
DATA=${DATA:-${RUN_ROOT}/data/positive-pairs-100k-v1/train.parquet}
MODEL_PATH=${MODEL_PATH:-${MODEL_ROOT}/sparse-v2-distill}

required=(
    "${SOURCE_ROOT}/scripts/audit_m1700_positive_pair_memory.py"
    "${SOURCE_ROOT}/scripts/train_m1690_paired_sparse_kd.py"
    "${DATA}"
    "${MODEL_PATH}/model.safetensors"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1700 memory-canary input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1700 memory output: %s\n' \
        "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${RUN_ROOT}/logs"
log_path="${RUN_ROOT}/logs/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_ROOT}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/audit_m1700_positive_pair_memory.py \
        --data "${DATA}" \
        --model-path "${MODEL_PATH}" \
        --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
