#!/usr/bin/env bash
set -euo pipefail

M1910_ROOT="${M1910_ROOT:-/home/huoju/leask/runs/ii42-m1910-latent-terms-native-bmp-v1}"
M1962_ROOT="${M1962_ROOT:-/home/huoju/leask/runs/ii42-m1962-m190-official-bmp-v1}"
SURFACE_DIR="${SURFACE_DIR:-${M1962_ROOT}/surface}"
INDEX_PATH="${INDEX_PATH:-${M1962_ROOT}/index/fiqa-b16-u32.bmp}"
OUTPUT_DIR="${OUTPUT_DIR:-${M1962_ROOT}/native}"
LOG_DIR="${LOG_DIR:-${M1962_ROOT}/logs}"
LOCK_DIR="${LOCK_DIR:-${M1962_ROOT}/locks}"
IMAGE="${IMAGE:-rust:1.88-bookworm}"
PYTHON="${PYTHON:-${M1910_ROOT}/bmp/venv/bin/python}"
SCRIPT="${SCRIPT:-${M1910_ROOT}/bmp/source/scripts/benchmark_m1660_official_bmp.py}"
PATCH="${PATCH:-${M1910_ROOT}/bmp/source/patches/bmp-0.2-exact-topk.patch}"

required=(
    "${PYTHON}"
    "${SCRIPT}"
    "${PATCH}"
    "${SURFACE_DIR}/summary.json"
    "${SURFACE_DIR}/fiqa.documents.npz"
    "${SURFACE_DIR}/fiqa.queries.npz"
    "${SURFACE_DIR}/fiqa.document_ids.txt"
    "${SURFACE_DIR}/fiqa.query_ids.txt"
    "${SURFACE_DIR}/fiqa.quality_qrels.json"
    "${SURFACE_DIR}/float_reference.json"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1962 input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p "${LOG_DIR}" "${LOCK_DIR}" "$(dirname "${INDEX_PATH}")"
exec 9>"${LOCK_DIR}/m1962-native.lock"
if ! flock -n 9; then
    printf 'another M1962 native runner owns the experiment lock\n' >&2
    exit 75
fi
if [[ -s "${OUTPUT_DIR}/summary.json" ]]; then
    printf 'M1962 native closure already complete: %s\n' "${OUTPUT_DIR}"
    exit 0
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'incomplete M1962 native output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${M1910_ROOT}/bmp/source/scripts" \
    "${IMAGE}" \
    "${PYTHON}" \
    "${SCRIPT}" \
    --documents "${SURFACE_DIR}/fiqa.documents.npz" \
    --queries "${SURFACE_DIR}/fiqa.queries.npz" \
    --document-ids "${SURFACE_DIR}/fiqa.document_ids.txt" \
    --query-ids "${SURFACE_DIR}/fiqa.query_ids.txt" \
    --qrels "${SURFACE_DIR}/fiqa.quality_qrels.json" \
    --float-reference "${SURFACE_DIR}/float_reference.json" \
    --engine-patch "${PATCH}" \
    --index "${INDEX_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${LOG_DIR}/native.log"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
