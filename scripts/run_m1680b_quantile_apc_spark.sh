#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1680-vt-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1680b-disjoint-quantile-apc-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
MODEL_PATH="${MODEL_PATH:-${RUN_ROOT}/runs/m1680-s2-500-step-vocabulary-adaptation-v1/mlm_model}"
DATA_ROOT="${DATA_ROOT:-${RUN_ROOT}/data/wikitext-103-raw-v1}"
MSMARCO_DATA="${MSMARCO_DATA:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco/train.jsonl}"
M1680_SUMMARY="${M1680_SUMMARY:-${RUN_ROOT}/runs/m1680-s2-500-step-vocabulary-adaptation-v1/summary.json}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/calibrate_m1680b_activation_potential.py"
    "${SOURCE_DIR}/scripts/audit_m1680_vocabulary_transfer.py"
    "${SOURCE_DIR}/scripts/train_m1680_vocabulary_adaptation.py"
    "${MODEL_PATH}/model.safetensors"
    "${DATA_ROOT}/0000.parquet"
    "${DATA_ROOT}/0001.parquet"
    "${MSMARCO_DATA}"
    "${M1680_SUMMARY}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1680B input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1680B output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/calibrate_m1680b_activation_potential.py \
        --model-path "${MODEL_PATH}" \
        --wikitext "${DATA_ROOT}/0000.parquet" "${DATA_ROOT}/0001.parquet" \
        --msmarco-data "${MSMARCO_DATA}" \
        --m1680-summary "${M1680_SUMMARY}" \
        --output-dir "${OUTPUT_DIR}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/quantile_apc_model/model.safetensors"
