#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-rust:1.88-bookworm}"
BASE="${BASE:-/home/huoju/leask/runs/ii42-m1910-latent-terms-native-bmp-v1}"
PYTHON="${PYTHON:-${BASE}/bmp/venv/bin/python}"
SCRIPT="${SCRIPT:-${BASE}/bmp/source/scripts/benchmark_m1660_official_bmp.py}"
PATCH="${PATCH:-${BASE}/bmp/source/patches/bmp-0.2-exact-topk.patch}"
SURFACE_ROOT="${SURFACE_ROOT:-${BASE}/runs/m1910a-m1540-fiqa-full-surface-v1}"
INDEX_DIR="${INDEX_DIR:-${BASE}/bmp/indexes}"
RUN_DIR="${RUN_DIR:-${BASE}/bmp/runs}"
LOG_DIR="${LOG_DIR:-${BASE}/bmp/logs}"

required=(
    "${PYTHON}"
    "${SCRIPT}"
    "${PATCH}"
)
for surface in full prune1; do
    required+=(
        "${SURFACE_ROOT}/${surface}/fiqa.documents.npz"
        "${SURFACE_ROOT}/${surface}/fiqa.queries.npz"
        "${SURFACE_ROOT}/${surface}/fiqa.document_ids.txt"
        "${SURFACE_ROOT}/${surface}/fiqa.query_ids.txt"
        "${SURFACE_ROOT}/${surface}/fiqa.quality_qrels.json"
        "${SURFACE_ROOT}/${surface}/float_reference.json"
    )
done
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1910 BMP input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p "${INDEX_DIR}" "${RUN_DIR}" "${LOG_DIR}"

run_surface() {
    local surface=$1
    local data_root="${SURFACE_ROOT}/${surface}"
    local output_dir="${RUN_DIR}/m1910-${surface}-fiqa-b16-u32-v1"
    local index_path="${INDEX_DIR}/${surface}-fiqa-b16-u32.bmp"
    local log_path="${LOG_DIR}/m1910-${surface}-fiqa-b16-u32-v1.log"

    if [[ -e "${output_dir}" ]]; then
        printf 'refusing to overwrite M1910 BMP output: %s\n' \
            "${output_dir}" >&2
        exit 73
    fi
    docker run --rm \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${BASE}/bmp/source/scripts" \
        "${IMAGE}" \
        "${PYTHON}" \
            "${SCRIPT}" \
            --documents "${data_root}/fiqa.documents.npz" \
            --queries "${data_root}/fiqa.queries.npz" \
            --document-ids "${data_root}/fiqa.document_ids.txt" \
            --query-ids "${data_root}/fiqa.query_ids.txt" \
            --qrels "${data_root}/fiqa.quality_qrels.json" \
            --float-reference "${data_root}/float_reference.json" \
            --engine-patch "${PATCH}" \
            --index "${index_path}" \
            --output-dir "${output_dir}" \
        2>&1 | tee "${log_path}"
    test -s "${output_dir}/summary.json"
    test -s "${output_dir}/summary.md"
}

run_surface full
run_surface prune1
