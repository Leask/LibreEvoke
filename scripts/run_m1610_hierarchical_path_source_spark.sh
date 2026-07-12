#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1610-retrieval-source-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
CACHE_DIR="${CACHE_DIR:-/home/huoju/leask/runs/ii42-m1600-balanced-discrete-v1/cache/bge-msmarco4k-v1}"
RUN_NAME="${RUN_NAME:-m1610a-s1-hierarchical-path-seed1610}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/train_m1610_hierarchical_path_source.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_discrete_posting.py"
    "${CACHE_DIR}/train.npz"
    "${CACHE_DIR}/validation.npz"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1610A input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1610A output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/train_m1610_hierarchical_path_source.py \
        --train-cache "${CACHE_DIR}/train.npz" \
        --validation-cache "${CACHE_DIR}/validation.npz" \
        --output-dir "${OUTPUT_DIR}" \
        --seed "${SEED:-1610}" \
        --depth "${TREE_DEPTH:-4}" \
        --branching "${TREE_BRANCHING:-8}" \
        --max-steps "${MAX_STEPS:-500}" \
        --batch-size "${BATCH_SIZE:-64}" \
        --balance-batch "${BALANCE_BATCH:-256}" \
        --learning-rate "${LEARNING_RATE:-0.0005}" \
        --logit-scale "${LOGIT_SCALE:-12.0}" \
        --margin "${MARGIN:-0.25}" \
        --lambda-symmetric "${LAMBDA_SYMMETRIC:-0.50}" \
        --lambda-margin "${LAMBDA_MARGIN:-1.00}" \
        --lambda-balance "${LAMBDA_BALANCE:-0.25}" \
        --positive-window "${POSITIVE_WINDOW:-32}" \
        --negative-start "${NEGATIVE_START:-128}" \
        --eval-every "${EVAL_EVERY:-50}" \
        --query-beam "${QUERY_BEAM:-256}" \
        --read-ratios "${READ_RATIOS:-0.075,0.15}" \
        --kmeans-samples "${KMEANS_SAMPLES:-20000}" \
        --kmeans-steps "${KMEANS_STEPS:-5}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1610}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
