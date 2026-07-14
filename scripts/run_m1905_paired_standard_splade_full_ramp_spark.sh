#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1905-paired-standard-splade-full-ramp-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
LOCK_DIR="${LOCK_DIR:-${RUN_ROOT}/locks}"
VENV="${VENV:-${RUN_ROOT}/venv}"
MODEL_PATH="${MODEL_PATH:-${RUN_ROOT}/models/distilbert-base-uncased}"
M1903_SUMMARY="${M1903_SUMMARY:-${RUN_ROOT}/runs/m1903-sae-splade-medium-depth-v1/summary.json}"
M1904_SUMMARY="${M1904_SUMMARY:-${RUN_ROOT}/runs/m1904-sae-splade-full-ramp-v1/summary.json}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

mkdir -p "${LOCK_DIR}"
exec 9>"${LOCK_DIR}/${RUN_NAME}.lock"
if ! flock -n 9; then
    printf 'another M1905 runner owns the experiment lock\n' >&2
    exit 75
fi

required=(
    "${SOURCE_DIR}/scripts/train_m1901_paired_sae_splade_canary.py"
    "${SOURCE_DIR}/scripts/train_m1902_sae_splade_depth_confirmation.py"
    "${SOURCE_DIR}/scripts/train_m1903_sae_splade_medium_depth.py"
    "${SOURCE_DIR}/scripts/train_m1904_sae_splade_full_ramp.py"
    "${SOURCE_DIR}/scripts/train_m1905_paired_standard_splade_full_ramp.py"
    "${VENV}/pyvenv.cfg"
    "${MODEL_PATH}/config.json"
    "${M1903_SUMMARY}"
    "${M1904_SUMMARY}"
    "${DATA_ROOT}/train.jsonl"
    "${DATA_ROOT}/validation.jsonl"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1905 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1905 output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/train_m1905_paired_standard_splade_full_ramp.py \
        --model-path "${MODEL_PATH}" \
        --m1903-summary "${M1903_SUMMARY}" \
        --m1904-summary "${M1904_SUMMARY}" \
        --train-data "${DATA_ROOT}/train.jsonl" \
        --validation-data "${DATA_ROOT}/validation.jsonl" \
        --output-dir "${OUTPUT_DIR}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
