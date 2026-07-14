#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
M1900_ROOT="${M1900_ROOT:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
M1914_ROOT="${M1914_ROOT:-/home/huoju/leask/runs/ii42-m1914-granite-fixed-support-v1}"
SOURCE_DIR="${SOURCE_DIR:-${M1900_ROOT}/source}"
VENV="${VENV:-${M1900_ROOT}/venv}"
MODEL_REVISION="${MODEL_REVISION:-ad82b1fd09541c998c8d45045d601c51fdb8a9b7}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--ibm-granite--granite-embedding-30m-sparse/snapshots/${MODEL_REVISION}}"
VALIDATION_DATA="${VALIDATION_DATA:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco/validation.jsonl}"
CALIBRATION_ROOT="${CALIBRATION_ROOT:-${M1914_ROOT}/calibration}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1915-granite-support-boundary-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/audit}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
LOCK_DIR="${LOCK_DIR:-${RUN_ROOT}/locks}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1915_granite_support_boundary.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
    "${VALIDATION_DATA}"
    "${CALIBRATION_ROOT}/summary.json"
    "${CALIBRATION_ROOT}/selected_calibrator.npz"
    "${VENV}/pyvenv.cfg"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1915A input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p "${LOG_DIR}" "${LOCK_DIR}"
exec 9>"${LOCK_DIR}/m1915a-support-boundary.lock"
if ! flock -n 9; then
    printf 'another M1915A runner owns the experiment lock\n' >&2
    exit 75
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1915A output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
    scripts/audit_m1915_granite_support_boundary.py \
    --model-path "${MODEL_PATH}" \
    --validation-data "${VALIDATION_DATA}" \
    --calibration-root "${CALIBRATION_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${LOG_DIR}/audit.log"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
