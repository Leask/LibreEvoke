#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1680-vt-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1680-s2-500-step-vocabulary-adaptation-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
MODEL_PATH="${MODEL_PATH:-${RUN_ROOT}/runs/m1680-s0-s1-vocabulary-transfer-audit-v1/vt_semantic_init_model}"
SOURCE_TOKENIZER="${SOURCE_TOKENIZER:-${RUN_ROOT}/models/modernbert-base}"
DATA_ROOT="${DATA_ROOT:-${RUN_ROOT}/data/wikitext-103-raw-v1}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/train_m1680_vocabulary_adaptation.py"
    "${SOURCE_DIR}/scripts/audit_m1680_vocabulary_transfer.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
    "${SOURCE_TOKENIZER}/tokenizer.json"
    "${DATA_ROOT}/0000.parquet"
    "${DATA_ROOT}/0001.parquet"
    "${DATA_ROOT}/SHA256SUMS"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1680 S2 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1680 S2 output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/train_m1680_vocabulary_adaptation.py \
        --model-path "${MODEL_PATH}" \
        --source-tokenizer "${SOURCE_TOKENIZER}" \
        --data "${DATA_ROOT}/0000.parquet" "${DATA_ROOT}/0001.parquet" \
        --output-dir "${OUTPUT_DIR}" \
        --steps "${STEPS:-500}" \
        --batch-size "${BATCH_SIZE:-16}" \
        --gradient-accumulation "${GRADIENT_ACCUMULATION:-4}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/mlm_model/model.safetensors"
test -s "${OUTPUT_DIR}/mlm_apc_c5_model/model.safetensors"
