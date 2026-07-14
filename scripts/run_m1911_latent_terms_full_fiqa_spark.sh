#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
SOURCE_DIR="${SOURCE_DIR:-${BASE}/source}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
VENV="${VENV:-${BASE}/venv}"
HF_CACHE="${HF_CACHE:-${BASE}/hf_cache}"
TRAINING_SUMMARY="${TRAINING_SUMMARY:-${BASE}/runs/m1911b-nomic-topk-sae-v1/summary.json}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
SURFACE_ROOT="${SURFACE_ROOT:-${BASE}/runs/m1911c-nomic-fiqa-surfaces-v1}"
SUMMARY_DIR="${SUMMARY_DIR:-${BASE}/runs/m1911c-nomic-fiqa-summary-v1}"
LOG_DIR="${LOG_DIR:-${BASE}/logs}"
LOCK_DIR="${LOCK_DIR:-${BASE}/locks}"

mkdir -p "${LOCK_DIR}"
exec 9>"${LOCK_DIR}/m1911-latent-terms-full-fiqa.lock"
if ! flock -n 9; then
    printf 'another M1911 FiQA runner owns the experiment lock\n' >&2
    exit 75
fi

required=(
    "${SOURCE_DIR}/scripts/prepare_m1911_latent_terms_bmp_surface.py"
    "${SOURCE_DIR}/scripts/summarize_m1911_latent_terms_fiqa.py"
    "${TRAINING_SUMMARY}"
    "${DATA_ROOT}/fiqa/documents.input.jsonl"
    "${DATA_ROOT}/fiqa/queries.input.jsonl"
    "${DATA_ROOT}/fiqa/quality_qrels.json"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1911 FiQA input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p "${LOG_DIR}"
docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    "${IMAGE}" \
    mkdir -p "${SURFACE_ROOT}"
mapfile -t rows < <(
    python3 -c \
        'import json,sys; p=json.load(open(sys.argv[1])); [print(f"{r['"'"'seed'"'"']}\t{r['"'"'checkpoint'"'"']}") for r in p['"'"'runs'"'"']]' \
        "${TRAINING_SUMMARY}"
)

for row in "${rows[@]}"; do
    seed="${row%%$'\t'*}"
    checkpoint="${row#*$'\t'}"
    output_dir="${SURFACE_ROOT}/seed-${seed}"
    if [[ -s "${output_dir}/summary.json" ]]; then
        continue
    fi
    docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${SOURCE_DIR}" \
        -e TOKENIZERS_PARALLELISM=false \
        "${IMAGE}" \
        "${VENV}/bin/python" \
        scripts/prepare_m1911_latent_terms_bmp_surface.py \
        --hf-cache "${HF_CACHE}" \
        --checkpoint "${checkpoint}" \
        --data-root "${DATA_ROOT}" \
        --output-dir "${output_dir}" \
        2>&1 | tee "${LOG_DIR}/m1911c-seed-${seed}-fiqa.log"
done

if [[ -s "${SUMMARY_DIR}/summary.json" ]]; then
    printf 'M1911 FiQA summary already complete: %s\n' "${SUMMARY_DIR}"
    exit 0
fi
docker run --rm --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
    scripts/summarize_m1911_latent_terms_fiqa.py \
    --training-summary "${TRAINING_SUMMARY}" \
    --surface-root "${SURFACE_ROOT}" \
    --output-dir "${SUMMARY_DIR}"
