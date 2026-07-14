#!/usr/bin/env bash
set -euo pipefail

DATASET="${DATASET:?set DATASET}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1934-fixed-budget-unseen-v1}"
SOURCE_DIR="${SOURCE_DIR:-/home/huoju/leask/dev/ii42-m327-work}"
M1900_ROOT="${M1900_ROOT:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
M1914_ROOT="${M1914_ROOT:-/home/huoju/leask/runs/ii42-m1914-granite-fixed-support-v1}"
MODEL_REVISION="${MODEL_REVISION:-ad82b1fd09541c998c8d45045d601c51fdb8a9b7}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--ibm-granite--granite-embedding-30m-sparse/snapshots/${MODEL_REVISION}}"
DATASET_ROOT="${DATASET_ROOT:-${RUN_ROOT}/data/${DATASET}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/surfaces/${DATASET}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
LOCK_DIR="${LOCK_DIR:-${RUN_ROOT}/locks}"
PY_IMAGE="${PY_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
PYTHON="${PYTHON:-${M1900_ROOT}/venv/bin/python}"
DOCUMENT_BATCH_SIZE="${DOCUMENT_BATCH_SIZE:-8}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-16}"

required=(
    "${SOURCE_DIR}/scripts/prepare_m1934_granite_transfer_surface.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
    "${M1914_ROOT}/calibration/summary.json"
    "${M1914_ROOT}/calibration/selected_calibrator.npz"
    "${DATASET_ROOT}/documents.input.jsonl"
    "${DATASET_ROOT}/queries.input.jsonl"
    "${DATASET_ROOT}/quality_qrels.json"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1934 input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p "${LOG_DIR}" "${LOCK_DIR}" "$(dirname "${OUTPUT_DIR}")"
exec 9>"${LOCK_DIR}/${DATASET}.lock"
if ! flock -n 9; then
    printf 'another M1934 runner owns %s\n' "${DATASET}" >&2
    exit 75
fi
if [[ -s "${OUTPUT_DIR}/summary.json" ]]; then
    printf 'M1934 surface already complete: %s\n' "${OUTPUT_DIR}"
    exit 0
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'incomplete M1934 surface: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    "${PY_IMAGE}" \
    "${PYTHON}" \
    scripts/prepare_m1934_granite_transfer_surface.py \
    --dataset "${DATASET}" \
    --model-path "${MODEL_PATH}" \
    --documents "${DATASET_ROOT}/documents.input.jsonl" \
    --queries "${DATASET_ROOT}/queries.input.jsonl" \
    --qrels "${DATASET_ROOT}/quality_qrels.json" \
    --calibration-root "${M1914_ROOT}/calibration" \
    --output-dir "${OUTPUT_DIR}" \
    --document-batch-size "${DOCUMENT_BATCH_SIZE}" \
    --query-batch-size "${QUERY_BATCH_SIZE}" \
    2>&1 | tee "${LOG_DIR}/${DATASET}-surface.log"

test -s "${OUTPUT_DIR}/summary.json"
