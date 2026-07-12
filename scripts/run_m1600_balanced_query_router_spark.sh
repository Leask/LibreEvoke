#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1600-balanced-discrete-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
CACHE_DIR="${CACHE_DIR:-${RUN_ROOT}/cache/bge-msmarco4k-v1}"
CODEBOOK_RUN="${CODEBOOK_RUN:-m1600a-s1b-multicode-capacity-seed1601}"
CODEBOOK_CHECKPOINT="${CODEBOOK_CHECKPOINT:-${RUN_ROOT}/runs/${CODEBOOK_RUN}/codebook-initial.pt}"
RUN_NAME="${RUN_NAME:-m1600a-s1c-balanced-query-router-seed1602}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/train_m1600_balanced_query_router.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_discrete_posting.py"
    "${CACHE_DIR}/train.npz"
    "${CACHE_DIR}/validation.npz"
    "${CODEBOOK_CHECKPOINT}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1600 router input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1600 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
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
        scripts/train_m1600_balanced_query_router.py \
        --train-cache "${CACHE_DIR}/train.npz" \
        --validation-cache "${CACHE_DIR}/validation.npz" \
        --codebook-checkpoint "${CODEBOOK_CHECKPOINT}" \
        --output-dir "${OUTPUT_DIR}" \
        --seed "${SEED:-1602}" \
        --router-rank "${ROUTER_RANK:-64}" \
        --max-steps "${MAX_STEPS:-1000}" \
        --batch-size "${BATCH_SIZE:-32}" \
        --learning-rate "${LEARNING_RATE:-0.0003}" \
        --read-ratio "${READ_RATIO:-0.15}" \
        --positive-keys "${POSITIVE_KEYS:-32}" \
        --hard-negatives "${HARD_NEGATIVES:-32}" \
        --eval-every "${EVAL_EVERY:-100}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1600}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
