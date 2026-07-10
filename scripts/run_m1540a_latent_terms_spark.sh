#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1540-latent-terms-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1540a-paper-shape-262k-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/data/psql_bm25s_sae_beir15_shared}"
REFERENCE_ROOT="${REFERENCE_ROOT:-/home/huoju/leask/runs/ii42-m1520-ursi-v1/references}"
M1520_BASELINE="${M1520_BASELINE:-/home/huoju/leask/runs/ii42-m1520-ursi-v1/m1520c/capacity-gate.json}"
TRAIN_CORPUS="${TRAIN_CORPUS:-${DATA_ROOT}/msmarco/documents.jsonl}"
HF_HOME="${HF_HOME:-/home/huoju/leask/hf_cache}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/research_sae_m1540_latent_terms_reproduction.py"
    "${MODEL_PATH}/config.json"
    "${TRAIN_CORPUS}"
    "${M1520_BASELINE}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1540A input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1540A container venv: %s\n' "${VENV}" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1540A output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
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
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/research_sae_m1540_latent_terms_reproduction.py \
        --model-path "${MODEL_PATH}" \
        --train-corpus "${TRAIN_CORPUS}" \
        --data-root "${DATA_ROOT}" \
        --reference-root "${REFERENCE_ROOT}" \
        --m1520-baseline "${M1520_BASELINE}" \
        --output-dir "${OUTPUT_DIR}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1540}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
