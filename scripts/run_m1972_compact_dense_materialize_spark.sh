#!/usr/bin/env bash
set -euo pipefail

DATASET="${DATASET:-fiqa}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1972-native-compact-dense-v1}"
M1970_ROOT="${M1970_ROOT:-/home/huoju/leask/runs/ii42-m1970-compact-dense-cascade-v1}"
SOURCE_DIR="${SOURCE_DIR:-${M1970_ROOT}/source}"
DENSE_ROOT="${DENSE_ROOT:-/home/huoju/leask/runs/m150-beir-full-pplx/${DATASET}}"
OFFICIAL_ROOT="${OFFICIAL_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}}"
INPUT_DIR="${INPUT_DIR:-${M1970_ROOT}/inputs/${DATASET}}"
BASIS="${BASIS:-${M1970_ROOT}/basis/shared5-1024.npz}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/artifacts/${DATASET}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
EXPECTED_DOCUMENT_ID_MODE="${EXPECTED_DOCUMENT_ID_MODE:-order}"
EXPECTED_QUERY_ID_MODE="${EXPECTED_QUERY_ID_MODE:-order}"

required=(
    "${SOURCE_DIR}/scripts/materialize_m1972_compact_dense_payload.py"
    "${DENSE_ROOT}/documents.jsonl"
    "${OFFICIAL_ROOT}/queries.jsonl"
    "${INPUT_DIR}/${DATASET}.document_ids.txt"
    "${INPUT_DIR}/${DATASET}.query_ids.txt"
    "${BASIS}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1972 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1972 artifact: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
docker run --rm \
    --user "$(id -u):$(id -g)" \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    "${IMAGE}" \
    python3 scripts/materialize_m1972_compact_dense_payload.py \
        --dataset "${DATASET}" \
        --dense-documents "${DENSE_ROOT}/documents.jsonl" \
        --dense-queries "${OFFICIAL_ROOT}/queries.jsonl" \
        --projection-basis "${BASIS}" \
        --expected-document-ids \
        "${INPUT_DIR}/${DATASET}.document_ids.txt" \
        --expected-document-id-mode "${EXPECTED_DOCUMENT_ID_MODE}" \
        --expected-query-ids "${INPUT_DIR}/${DATASET}.query_ids.txt" \
        --expected-query-id-mode "${EXPECTED_QUERY_ID_MODE}" \
        --dimensions 256 \
        --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${LOG_DIR}/${DATASET}-materialize.log"

test -s "${OUTPUT_DIR}/manifest.json"
