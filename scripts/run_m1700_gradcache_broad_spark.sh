#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1700-positive-curriculum-v1}
SOURCE_ROOT=${SOURCE_ROOT:-${RUN_ROOT}/source}
VENV=${VENV:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1/venv}
MODEL_ROOT=${MODEL_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1/models}
CLEARML_CONFIG_FILE=${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}
RUN_NAME=${RUN_NAME:-m1700-gradcache-broad-50-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}
DATA=${DATA:-${RUN_ROOT}/data/positive-pairs-102400-v1/train.parquet}
MODEL_PATH=${MODEL_PATH:-${MODEL_ROOT}/sparse-v2-distill}

required=(
    "${SOURCE_ROOT}/scripts/train_m1700_gradcache_broad.py"
    "${SOURCE_ROOT}/scripts/train_m1700_gradcache_canary.py"
    "${SOURCE_ROOT}/scripts/audit_m1700_positive_pair_memory.py"
    "${SOURCE_ROOT}/scripts/train_m1690_paired_sparse_kd.py"
    "${DATA}"
    "${MODEL_PATH}/model.safetensors"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1700 broad-training input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1700 broad output: %s\n' \
        "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${RUN_ROOT}/logs"
log_path="${RUN_ROOT}/logs/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -e CLEARML_API_HOST=http://100.116.110.26:8008 \
    -e CLEARML_WEB_HOST=http://100.116.110.26:8080 \
    -e CLEARML_FILES_HOST=http://100.116.110.26:8081 \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_ROOT}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/train_m1700_gradcache_broad.py \
        --data "${DATA}" \
        --model-path "${MODEL_PATH}" \
        --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
for step in 10 25 50; do
    test -s "${OUTPUT_DIR}/checkpoint-step${step}/model.safetensors"
done
