#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/huoju/leask/runs/ii42-m1919-pplx-tied-vocab-v1}"
SOURCE_DIR="${SOURCE_DIR:-/home/huoju/leask/dev/ii42-m327-work}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1/venv}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1/models/pplx-embed-v1-0.6B}"
TEACHER_DATA="${TEACHER_DATA:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1/teacher-observability-s1b-scaled/heldout.teacher.jsonl}"
RUN_TAG="${RUN_TAG:-canary128-seed1919}"
OUTPUT="${ROOT}/${RUN_TAG}.json"
LOG="${ROOT}/logs/${RUN_TAG}.log"

required=(
    "${SOURCE_DIR}/scripts/audit_m1919_pplx_tied_vocabulary_posting.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
    "${TEACHER_DATA}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1919 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT}" ]]; then
    printf 'refusing to overwrite M1919 output: %s\n' "${OUTPUT}" >&2
    exit 73
fi

mkdir -p "${ROOT}/logs"
docker run --rm --gpus all --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    nvcr.io/nvidia/pytorch:26.03-py3 \
    "${VENV}/bin/python" \
        scripts/audit_m1919_pplx_tied_vocabulary_posting.py \
        --model-path "${MODEL_PATH}" \
        --teacher-data "${TEACHER_DATA}" \
        --output-json "${OUTPUT}" \
        --row-limit "${ROW_LIMIT:-128}" \
        --candidate-count "${CANDIDATE_COUNT:-8}" \
        --query-top-k "${QUERY_TOP_K:-16,32,64}" \
        --document-top-k "${DOCUMENT_TOP_K:-64,128,256}" \
        --batch-size "${BATCH_SIZE:-4}" \
        --device cuda \
    2>&1 | tee "${LOG}"

test -s "${OUTPUT}"
