#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
SOURCE_DIR="${SOURCE_DIR:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/source}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1}"
RUN_NAME="${RUN_NAME:-m1530a-head-256-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-${RUN_ROOT}/venv}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a}"
CODEBOOK="${CODEBOOK:-/home/huoju/leask/runs/ii42-m1520-ursi-v1/m1520c/codebook-32k.pt}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco}"
TRAIN_DATA="${TRAIN_DATA:-${DATA_ROOT}/train.jsonl}"
VALIDATION_DATA="${VALIDATION_DATA:-${DATA_ROOT}/validation.jsonl}"
HF_HOME="${HF_HOME:-/home/huoju/leask/hf_cache}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"
MIN_FREE_GB="${MIN_FREE_GB:-20}"
EXPECTED_CODEBOOK_SHA="${EXPECTED_CODEBOOK_SHA:-e699d795a78c8fe7b117fac1027684d80202f730528f93424306b7de77de550d}"
EXPECTED_TRAIN_SHA="${EXPECTED_TRAIN_SHA:-06e73f592d9d0ea511328d742b8a5aaf03266193035276b70e877e5430f5a0da}"
EXPECTED_VALIDATION_SHA="${EXPECTED_VALIDATION_SHA:-388900d46275995063394547771d2b13a8b14ec287f6471cac492cc8fa674255}"

MAX_STEPS="${MAX_STEPS:-200}"
TRAIN_LIMIT="${TRAIN_LIMIT:-256}"
VALIDATION_LIMIT="${VALIDATION_LIMIT:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
MAX_LENGTH="${MAX_LENGTH:-192}"
EVAL_EVERY="${EVAL_EVERY:-50}"
LOGGING_EVERY="${LOGGING_EVERY:-10}"
CLEARML_PROJECT="${CLEARML_PROJECT:-II42/M1530}"
CLEARML_TASK="${CLEARML_TASK:-${RUN_NAME}}"

required_files=(
    "${SOURCE_DIR}/scripts/train_m1530_retrieval_ursi_head.py"
    "${MODEL_PATH}/config.json"
    "${CODEBOOK}"
    "${TRAIN_DATA}"
    "${VALIDATION_DATA}"
    "${CLEARML_CONFIG_FILE}"
)
for path in "${required_files[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing required M1530A input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1530A container venv: %s\n' "${VENV}" >&2
    exit 66
fi
declare -A expected_hashes=(
    ["${CODEBOOK}"]="${EXPECTED_CODEBOOK_SHA}"
    ["${TRAIN_DATA}"]="${EXPECTED_TRAIN_SHA}"
    ["${VALIDATION_DATA}"]="${EXPECTED_VALIDATION_SHA}"
)
for path in "${!expected_hashes[@]}"; do
    actual_sha="$(sha256sum "${path}" | awk '{print $1}')"
    if [[ "${actual_sha}" != "${expected_hashes[${path}]}" ]]; then
        printf 'M1530A input hash mismatch: %s\n' "${path}" >&2
        exit 65
    fi
done

if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1530A output: %s\n' \
        "${OUTPUT_DIR}" >&2
    exit 73
fi

free_kb="$(df -Pk "$(dirname "${RUN_ROOT}")" | awk 'NR==2 {print $4}')"
required_kb="$((MIN_FREE_GB * 1024 * 1024))"
if ((free_kb < required_kb)); then
    printf 'refusing M1530A: free_kb=%s required_kb=%s\n' \
        "${free_kb}" "${required_kb}" >&2
    exit 75
fi

mkdir -p "${LOG_DIR}"
docker run --rm --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    "${IMAGE}" \
    "${VENV}/bin/python" -c \
        'from clearml.backend_api import Session; Session()' \
    >/dev/null

log_path="${LOG_DIR}/${RUN_NAME}.log"
printf 'starting M1530A run=%s output=%s\n' \
    "${RUN_NAME}" "${OUTPUT_DIR}" | tee "${log_path}"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    -e HF_HOME="${HF_HOME}" \
    -e TOKENIZERS_PARALLELISM=false \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    -e M1530_CONTAINER_IMAGE="${IMAGE}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/train_m1530_retrieval_ursi_head.py \
        --model-path "${MODEL_PATH}" \
        --codebook "${CODEBOOK}" \
        --train-data "${TRAIN_DATA}" \
        --validation-data "${VALIDATION_DATA}" \
        --output-dir "${OUTPUT_DIR}" \
        --max-steps "${MAX_STEPS}" \
        --train-limit "${TRAIN_LIMIT}" \
        --validation-limit "${VALIDATION_LIMIT}" \
        --batch-size "${BATCH_SIZE}" \
        --grad-accum "${GRAD_ACCUM}" \
        --learning-rate "${LEARNING_RATE}" \
        --max-length "${MAX_LENGTH}" \
        --eval-every "${EVAL_EVERY}" \
        --logging-every "${LOGGING_EVERY}" \
        --clearml-project "${CLEARML_PROJECT}" \
        --clearml-task "${CLEARML_TASK}" \
    2>&1 | tee -a "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
printf 'completed M1530A run=%s summary=%s\n' \
    "${RUN_NAME}" "${OUTPUT_DIR}/summary.json" | tee -a "${log_path}"
