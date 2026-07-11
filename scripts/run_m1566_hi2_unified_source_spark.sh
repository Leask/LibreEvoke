#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1566-hi2-unified-source-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1566a-fiqa-hi2-unified-source-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
REFERENCE_ROOT="${REFERENCE_ROOT:-${DATA_ROOT}}"
M1565_ROOT="${M1565_ROOT:-/home/huoju/leask/runs/ii42-m1565-fixed-budget-route-frontier-v1/runs/m1565a-fiqa-fixed-budget-frontier-v1}"
BASIS="${BASIS:-${M1565_ROOT}/route_basis.npz}"
BASIS_SHA256="${BASIS_SHA256:-46c2a0fe2b0b453c91d7bf40cecbab3e3c2bcbc02289ee88fd05400a91e4f9ee}"
M1565_SUMMARY="${M1565_SUMMARY:-${M1565_ROOT}/summary.json}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1566_hi2_unified_source.py"
    "${SOURCE_DIR}/scripts/research_sae_m1563_soar_spilled_route.py"
    "${SOURCE_DIR}/scripts/research_sae_m393_mteb_tail_bm25_eval.py"
    "${DATA_ROOT}/fiqa/documents.jsonl"
    "${DATA_ROOT}/fiqa/queries.jsonl"
    "${REFERENCE_ROOT}/fiqa/quality_qrels.json"
    "${BASIS}"
    "${M1565_SUMMARY}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1566 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1566 container venv: %s\n' "${VENV}" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1566 output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/audit_m1566_hi2_unified_source.py \
        --basis "${BASIS}" \
        --basis-sha256 "${BASIS_SHA256}" \
        --data-root "${DATA_ROOT}" \
        --reference-root "${REFERENCE_ROOT}" \
        --m1565-summary "${M1565_SUMMARY}" \
        --output-dir "${OUTPUT_DIR}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1566}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/candidate_surface.npz"
test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
