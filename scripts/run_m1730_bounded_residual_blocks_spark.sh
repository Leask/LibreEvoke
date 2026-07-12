#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1730-residual-blocks-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
M1600_ROOT="${M1600_ROOT:-/home/huoju/leask/runs/ii42-m1600-balanced-discrete-v1}"
TEACHER_ROOT="${TEACHER_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
CACHE_DIR="${CACHE_DIR:-${M1600_ROOT}/cache/bge-msmarco10k-v1}"
CODEBOOK_RUN="${CODEBOOK_RUN:-m1600a-s2b-multicode-capacity10k-seed1601}"
CODEBOOK_CHECKPOINT="${CODEBOOK_CHECKPOINT:-${M1600_ROOT}/runs/${CODEBOOK_RUN}/codebook-initial.pt}"
BM25_CACHE="${BM25_CACHE:-/home/huoju/leask/runs/ii42-m1726-fullscale-load-v1/cache/bm25-full-v1/validation.npz}"
RUN_NAME="${RUN_NAME:-m1730a-bounded-residual-blocks-seed1730-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"

required=(
    "${SOURCE_DIR}/scripts/audit_m1730_bounded_residual_blocks.py"
    "${SOURCE_DIR}/scripts/audit_m1727_additive_residual_namespace.py"
    "${SOURCE_DIR}/scripts/audit_m1710_score_decomposable_posting.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_discrete_posting.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_query_router.py"
    "${SOURCE_DIR}/scripts/train_m1722_residual_native_router.py"
    "${SOURCE_DIR}/scripts/research_sae_m393_mteb_tail_bm25_eval.py"
    "${CACHE_DIR}/train.npz"
    "${CACHE_DIR}/validation.npz"
    "${CODEBOOK_CHECKPOINT}"
    "${TEACHER_ROOT}/validation.jsonl"
    "${BM25_CACHE}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1730 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1730 container venv: %s\n' "${VENV}" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1730 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/audit_m1730_bounded_residual_blocks.py \
        --train-cache "${CACHE_DIR}/train.npz" \
        --validation-cache "${CACHE_DIR}/validation.npz" \
        --validation-text-data "${TEACHER_ROOT}/validation.jsonl" \
        --codebook-checkpoint "${CODEBOOK_CHECKPOINT}" \
        --bm25-cache "${BM25_CACHE}" \
        --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
