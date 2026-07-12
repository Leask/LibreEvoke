#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-rust:1.88-bookworm}
BASE=${BASE:-/home/huoju/leask/runs/ii42-m1700-positive-curriculum-v1/bmp}
PYTHON=${PYTHON:-${BASE}/venv/bin/python}
SCRIPT=${SCRIPT:-${BASE}/source/scripts/benchmark_m1660_official_bmp.py}
PATCH=${PATCH:-${BASE}/source/patches/bmp-0.2-exact-topk.patch}
ROOT_DATA=${ROOT_DATA:-${BASE}/data/root}
CANDIDATE_DATA=${CANDIDATE_DATA:-${BASE}/data/canary4}
INDEX_DIR=${INDEX_DIR:-${BASE}/indexes}
RUN_DIR=${RUN_DIR:-${BASE}/runs}
LOG_DIR=${LOG_DIR:-${BASE}/logs}
ROOT_RUN=${ROOT_RUN:-m1700-linux-root-fiqa-b16-u32-v1}
CANDIDATE_RUN=${CANDIDATE_RUN:-m1700-linux-canary4-fiqa-b16-u32-v1}

required=(
    "${PYTHON}"
    "${SCRIPT}"
    "${PATCH}"
    "${ROOT_DATA}/fiqa.documents.npz"
    "${ROOT_DATA}/fiqa.queries.npz"
    "${ROOT_DATA}/fiqa.document_ids.txt"
    "${ROOT_DATA}/fiqa.query_ids.txt"
    "${ROOT_DATA}/fiqa.quality_qrels.json"
    "${ROOT_DATA}/m1640-fiqa-float-summary.json"
    "${CANDIDATE_DATA}/fiqa.documents.npz"
    "${CANDIDATE_DATA}/fiqa.queries.npz"
    "${CANDIDATE_DATA}/fiqa.document_ids.txt"
    "${CANDIDATE_DATA}/fiqa.query_ids.txt"
    "${CANDIDATE_DATA}/fiqa.quality_qrels.json"
    "${CANDIDATE_DATA}/m1700-canary4-fiqa-float-summary.json"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1700 Linux BMP input: %s\n' "${path}" >&2
        exit 66
    fi
done

root_output="${RUN_DIR}/${ROOT_RUN}"
candidate_output="${RUN_DIR}/${CANDIDATE_RUN}"
root_index="${INDEX_DIR}/root-fiqa-b16-u32.bmp"
candidate_index="${INDEX_DIR}/canary4-fiqa-b16-u32.bmp"
for path in "${root_output}" "${candidate_output}"; do
    if [[ -e "${path}" ]]; then
        printf 'refusing to overwrite M1700 Linux BMP output: %s\n' \
            "${path}" >&2
        exit 73
    fi
done

mkdir -p "${INDEX_DIR}" "${RUN_DIR}" "${LOG_DIR}"

run_surface() {
    local data_root=$1
    local float_reference=$2
    local index_path=$3
    local output_dir=$4
    local log_path=$5

    docker run --rm \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${BASE}/source/scripts" \
        "${IMAGE}" \
        "${PYTHON}" \
            "${SCRIPT}" \
            --documents "${data_root}/fiqa.documents.npz" \
            --queries "${data_root}/fiqa.queries.npz" \
            --document-ids "${data_root}/fiqa.document_ids.txt" \
            --query-ids "${data_root}/fiqa.query_ids.txt" \
            --qrels "${data_root}/fiqa.quality_qrels.json" \
            --float-reference "${float_reference}" \
            --engine-patch "${PATCH}" \
            --index "${index_path}" \
            --output-dir "${output_dir}" \
        2>&1 | tee "${log_path}"
    test -s "${output_dir}/summary.json"
    test -s "${output_dir}/summary.md"
}

run_surface \
    "${ROOT_DATA}" \
    "${ROOT_DATA}/m1640-fiqa-float-summary.json" \
    "${root_index}" \
    "${root_output}" \
    "${LOG_DIR}/${ROOT_RUN}.log"

run_surface \
    "${CANDIDATE_DATA}" \
    "${CANDIDATE_DATA}/m1700-canary4-fiqa-float-summary.json" \
    "${candidate_index}" \
    "${candidate_output}" \
    "${LOG_DIR}/${CANDIDATE_RUN}.log"
