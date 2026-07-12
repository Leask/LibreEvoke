#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1721-clear-residual-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1721a-clear-residual-factorability-shared3-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/data/psql_bm25s_sae_beir15_shared}"
REFERENCE_ROOT="${REFERENCE_ROOT:-/home/huoju/leask/runs/ii42-m1520-ursi-v1/references}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1721_clear_residual_factorability.py"
    "${SOURCE_DIR}/scripts/audit_m1720_lexical_quotient_residual.py"
    "${SOURCE_DIR}/scripts/audit_m1520_ursi_posting_surface.py"
    "${SOURCE_DIR}/scripts/research_sae_m1541_pooled_dense_posting_capacity.py"
    "${DATA_ROOT}/nfcorpus/documents.jsonl"
    "${DATA_ROOT}/scifact/documents.jsonl"
    "${DATA_ROOT}/fiqa/documents.jsonl"
    "${REFERENCE_ROOT}/nfcorpus/quality_qrels.json"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1721 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1721 container venv: %s\n' "${VENV}" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1721 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --ipc=host \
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
        scripts/audit_m1721_clear_residual_factorability.py \
        --data-root "${DATA_ROOT}" \
        --reference-root "${REFERENCE_ROOT}" \
        --output-dir "${OUTPUT_DIR}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1721}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
