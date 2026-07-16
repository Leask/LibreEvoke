#!/usr/bin/env bash
set -euo pipefail

M1910_ROOT="${M1910_ROOT:-/home/huoju/leask/runs/ii42-m1910-latent-terms-native-bmp-v1}"
M1960_ROOT="${M1960_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
M1963_ROOT="${M1963_ROOT:-/home/huoju/leask/runs/ii42-m1963-m190-bmp-full15-v1}"
SOURCE_DIR="${SOURCE_DIR:-${M1963_ROOT}/source}"
DATASETS="${DATASETS:-nq dbpedia-entity hotpotqa fever climate-fever}"
IMAGE="${IMAGE:-rust:1.88-bookworm}"
PYTHON="${PYTHON:-${M1910_ROOT}/bmp/venv/bin/python}"
SCRIPT="${SCRIPT:-${SOURCE_DIR}/benchmark_m1963_m190_bmp_quality.py}"
PATCH="${PATCH:-${M1910_ROOT}/bmp/source/patches/bmp-0.2-exact-topk.patch}"
PYTHONPATH_VALUE="${M1910_ROOT}/bmp/source/scripts:${SOURCE_DIR}"

required=(
    "${PYTHON}"
    "${SCRIPT}"
    "${PATCH}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1963 input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p "${M1963_ROOT}/indexes" "${M1963_ROOT}/runs" \
    "${M1963_ROOT}/logs" "${M1963_ROOT}/locks"
exec 9>"${M1963_ROOT}/locks/m1963-native.lock"
if ! flock -n 9; then
    printf 'another M1963 runner owns the experiment lock\n' >&2
    exit 75
fi

for dataset in ${DATASETS}; do
    surface="${M1960_ROOT}/surfaces/${dataset}"
    manifest="${surface}/manifest.json"
    documents="${surface}/${dataset}.sae.documents.npz"
    queries="${surface}/${dataset}.sae.queries.npz"
    document_ids="${surface}/${dataset}.document_ids.txt"
    query_ids="${surface}/${dataset}.query_ids.txt"
    qrels=$(python3 - "${manifest}" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding='utf-8'))
print(payload['inputs']['qrels']['path'])
PY
)
    output="${M1963_ROOT}/runs/${dataset}"
    index="${M1963_ROOT}/indexes/${dataset}-b16-u32.bmp"
    log_path="${M1963_ROOT}/logs/${dataset}.log"
    for path in "${manifest}" "${documents}" "${queries}" \
        "${document_ids}" "${query_ids}" "${qrels}"; do
        if [[ ! -s "${path}" ]]; then
            printf 'missing M1963 dataset input: %s\n' "${path}" >&2
            exit 66
        fi
    done
    if [[ -s "${output}/summary.json" ]]; then
        printf '[m1963] complete dataset=%s\n' "${dataset}"
        continue
    fi
    if [[ -e "${output}" ]]; then
        printf 'incomplete M1963 output: %s\n' "${output}" >&2
        exit 73
    fi
    printf '[m1963] dataset=%s\n' "${dataset}"
    docker run --rm \
        -v /home/huoju/leask:/home/huoju/leask \
        -e "PYTHONPATH=${PYTHONPATH_VALUE}" \
        -w "${SOURCE_DIR}" \
        "${IMAGE}" \
        "${PYTHON}" \
        "${SCRIPT}" \
        --documents "${documents}" \
        --queries "${queries}" \
        --document-ids "${document_ids}" \
        --query-ids "${query_ids}" \
        --qrels "${qrels}" \
        --source-manifest "${manifest}" \
        --dataset "${dataset}" \
        --engine-patch "${PATCH}" \
        --index "${index}" \
        --output-dir "${output}" \
        2>&1 | tee "${log_path}"
    test -s "${output}/summary.json"
    test -s "${output}/summary.md"
done
