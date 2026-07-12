#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
M1610_ROOT="${M1610_ROOT:-/home/huoju/leask/runs/ii42-m1610-retrieval-source-v1}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1800-token-routed-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1804a-geometry-token-router-seed1804}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"
DEFAULT_DATA_ROOT="/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1"
DEFAULT_DATA_ROOT+="/data/en-msmarco"
TRAIN_DATA="${TRAIN_DATA:-${DEFAULT_DATA_ROOT}/train.jsonl}"
VALIDATION_DATA="${VALIDATION_DATA:-${DEFAULT_DATA_ROOT}/validation.jsonl}"
TRAIN_DENSE="${TRAIN_DENSE:-${M1610_ROOT}/cache/bge-msmarco1k-v1/train.npz}"
VALIDATION_DENSE="${VALIDATION_DENSE:-${M1610_ROOT}/cache/bge-msmarco1k-v1/validation.npz}"
TRAIN_TOKENS="${TRAIN_TOKENS:-${M1610_ROOT}/cache/bge-token-msmarco1k-v1/train.npz}"
VALIDATION_TOKENS="${VALIDATION_TOKENS:-${M1610_ROOT}/cache/bge-token-msmarco1k-v1/validation.npz}"
CHECKPOINT_ROOT="${M1610_ROOT}/runs/m1610b-s2-capacity8192-seed1611"
ROUTER_CHECKPOINT="${ROUTER_CHECKPOINT:-${CHECKPOINT_ROOT}/checkpoint-initial.pt}"

required=(
    "${SOURCE_DIR}/scripts/train_m1804_geometry_token_router.py"
    "${SOURCE_DIR}/scripts/train_m1803_token_alignment_router.py"
    "${TRAIN_DENSE}"
    "${VALIDATION_DENSE}"
    "${TRAIN_TOKENS}"
    "${VALIDATION_TOKENS}"
    "${TRAIN_DATA}"
    "${VALIDATION_DATA}"
    "${ROUTER_CHECKPOINT}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1804 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1804 output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/train_m1804_geometry_token_router.py \
        --train-dense-cache "${TRAIN_DENSE}" \
        --validation-dense-cache "${VALIDATION_DENSE}" \
        --train-token-cache "${TRAIN_TOKENS}" \
        --validation-token-cache "${VALIDATION_TOKENS}" \
        --train-data "${TRAIN_DATA}" \
        --validation-data "${VALIDATION_DATA}" \
        --router-checkpoint "${ROUTER_CHECKPOINT}" \
        --output-dir "${OUTPUT_DIR}" \
        --seed "${SEED:-1804}" \
        --rank "${RANK:-8}" \
        --steps "${STEPS:-128}" \
        --batch-size "${BATCH_SIZE:-256}" \
        --learning-rate "${LEARNING_RATE:-0.0003}" \
        --weight-decay "${WEIGHT_DECAY:-0.01}" \
        --margin "${MARGIN:-0.10}" \
        --lambda-kl "${LAMBDA_KL:-0.10}" \
        --lambda-delta "${LAMBDA_DELTA:-1.0}" \
        --hard-keys "${HARD_KEYS:-16}" \
        --anchor-keys "${ANCHOR_KEYS:-64}" \
        --milestones "${MILESTONES:-1,2,4,8,16,32,64,128}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1800}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
