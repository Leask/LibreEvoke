#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
M1900_ROOT="${M1900_ROOT:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
SOURCE_DIR="${SOURCE_DIR:-${M1900_ROOT}/source}"
VENV="${VENV:-${M1900_ROOT}/venv}"
MODEL_REVISION="${MODEL_REVISION:-ad82b1fd09541c998c8d45045d601c51fdb8a9b7}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--ibm-granite--granite-embedding-30m-sparse/snapshots/${MODEL_REVISION}}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1914-granite-fixed-support-v1}"
CACHE_ROOT="${CACHE_ROOT:-${RUN_ROOT}/cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/calibration}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
LOCK_DIR="${LOCK_DIR:-${RUN_ROOT}/locks}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/prepare_m1914_granite_calibration_cache.py"
    "${SOURCE_DIR}/scripts/train_m1914_granite_fixed_support_calibrator.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
    "${DATA_ROOT}/train.jsonl"
    "${DATA_ROOT}/validation.jsonl"
    "${VENV}/pyvenv.cfg"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1914 input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p "${LOG_DIR}" "${LOCK_DIR}"
exec 9>"${LOCK_DIR}/m1914-fixed-support.lock"
if ! flock -n 9; then
    printf 'another M1914 runner owns the experiment lock\n' >&2
    exit 75
fi

if [[ ! -s "${CACHE_ROOT}/summary.json" ]]; then
    if [[ -e "${CACHE_ROOT}" ]]; then
        printf 'incomplete M1914 cache: %s\n' "${CACHE_ROOT}" >&2
        exit 73
    fi
    docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${SOURCE_DIR}" \
        "${IMAGE}" \
        "${VENV}/bin/python" \
        scripts/prepare_m1914_granite_calibration_cache.py \
        --model-path "${MODEL_PATH}" \
        --train-data "${DATA_ROOT}/train.jsonl" \
        --validation-data "${DATA_ROOT}/validation.jsonl" \
        --output-dir "${CACHE_ROOT}" \
        2>&1 | tee "${LOG_DIR}/cache.log"
fi

if [[ -s "${OUTPUT_DIR}/summary.json" ]]; then
    printf 'M1914 calibration already complete: %s\n' "${OUTPUT_DIR}"
    exit 0
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'incomplete M1914 calibration: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
    scripts/train_m1914_granite_fixed_support_calibrator.py \
    --cache-root "${CACHE_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${LOG_DIR}/calibration.log"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
