#!/usr/bin/env bash
set -euo pipefail

M1900_ROOT="${M1900_ROOT:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
M1910_ROOT="${M1910_ROOT:-/home/huoju/leask/runs/ii42-m1910-latent-terms-native-bmp-v1}"
M1913_ROOT="${M1913_ROOT:-/home/huoju/leask/runs/ii42-m1913-granite-30m-sparse-native-v1}"
M1914_ROOT="${M1914_ROOT:-/home/huoju/leask/runs/ii42-m1914-granite-fixed-support-v1}"
SOURCE_DIR="${SOURCE_DIR:-${M1900_ROOT}/source}"
PARENT_SURFACE="${PARENT_SURFACE:-${M1913_ROOT}/surface}"
CALIBRATION_ROOT="${CALIBRATION_ROOT:-${M1914_ROOT}/calibration}"
SURFACE_DIR="${SURFACE_DIR:-${M1914_ROOT}/fiqa-surface}"
INDEX_PATH="${INDEX_PATH:-${M1914_ROOT}/index/fiqa-b16-u32.bmp}"
OUTPUT_DIR="${OUTPUT_DIR:-${M1914_ROOT}/native}"
LOG_DIR="${LOG_DIR:-${M1914_ROOT}/logs}"
LOCK_DIR="${LOCK_DIR:-${M1914_ROOT}/locks}"
PY_IMAGE="${PY_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUST_IMAGE="${RUST_IMAGE:-rust:1.88-bookworm}"
PYTHON="${PYTHON:-${M1900_ROOT}/venv/bin/python}"
BMP_PYTHON="${BMP_PYTHON:-${M1910_ROOT}/bmp/venv/bin/python}"
BMP_SCRIPT="${BMP_SCRIPT:-${M1910_ROOT}/bmp/source/scripts/benchmark_m1660_official_bmp.py}"
BMP_PATCH="${BMP_PATCH:-${M1910_ROOT}/bmp/source/patches/bmp-0.2-exact-topk.patch}"

required=(
    "${SOURCE_DIR}/scripts/apply_m1914_granite_calibrator_surface.py"
    "${PARENT_SURFACE}/summary.json"
    "${PARENT_SURFACE}/fiqa.documents.npz"
    "${PARENT_SURFACE}/fiqa.queries.npz"
    "${CALIBRATION_ROOT}/summary.json"
    "${CALIBRATION_ROOT}/selected_calibrator.npz"
    "${BMP_SCRIPT}"
    "${BMP_PATCH}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1914 native input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p "${LOG_DIR}" "${LOCK_DIR}" "$(dirname "${INDEX_PATH}")"
exec 9>"${LOCK_DIR}/m1914-native.lock"
if ! flock -n 9; then
    printf 'another M1914 native runner owns the experiment lock\n' >&2
    exit 75
fi

if [[ ! -s "${SURFACE_DIR}/summary.json" ]]; then
    if [[ -e "${SURFACE_DIR}" ]]; then
        printf 'incomplete M1914 FiQA surface: %s\n' "${SURFACE_DIR}" >&2
        exit 73
    fi
    docker run --rm \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${SOURCE_DIR}" \
        "${PY_IMAGE}" \
        "${PYTHON}" \
        scripts/apply_m1914_granite_calibrator_surface.py \
        --parent-surface "${PARENT_SURFACE}" \
        --calibration-root "${CALIBRATION_ROOT}" \
        --output-dir "${SURFACE_DIR}" \
        2>&1 | tee "${LOG_DIR}/fiqa-surface.log"
fi

if [[ -s "${OUTPUT_DIR}/summary.json" ]]; then
    printf 'M1914 native closure already complete: %s\n' "${OUTPUT_DIR}"
    exit 0
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'incomplete M1914 native output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${M1910_ROOT}/bmp/source/scripts" \
    "${RUST_IMAGE}" \
    "${BMP_PYTHON}" \
    "${BMP_SCRIPT}" \
    --documents "${SURFACE_DIR}/fiqa.documents.npz" \
    --queries "${SURFACE_DIR}/fiqa.queries.npz" \
    --document-ids "${SURFACE_DIR}/fiqa.document_ids.txt" \
    --query-ids "${SURFACE_DIR}/fiqa.query_ids.txt" \
    --qrels "${SURFACE_DIR}/fiqa.quality_qrels.json" \
    --float-reference "${SURFACE_DIR}/float_reference.json" \
    --engine-patch "${BMP_PATCH}" \
    --index "${INDEX_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${LOG_DIR}/native.log"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
