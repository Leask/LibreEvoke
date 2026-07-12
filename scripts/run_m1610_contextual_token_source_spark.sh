#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1610-retrieval-source-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
DENSE_CACHE_DIR="${DENSE_CACHE_DIR:-${RUN_ROOT}/cache/bge-msmarco1k-v1}"
TOKEN_CACHE_DIR="${TOKEN_CACHE_DIR:-${RUN_ROOT}/cache/bge-token-msmarco1k-v1}"
RUN_NAME="${RUN_NAME:-m1610b-s1-contextual-token-seed1611}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"
DEFAULT_MODEL_PATH="/home/huoju/leask/hf_cache/hub/"
DEFAULT_MODEL_PATH+="models--BAAI--bge-base-en-v1.5/snapshots/"
DEFAULT_MODEL_PATH+="a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
MODEL_PATH="${MODEL_PATH:-${DEFAULT_MODEL_PATH}}"
TEACHER_ROOT="${TEACHER_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco}"

required=(
    "${SOURCE_DIR}/scripts/train_m1610_contextual_token_source.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_discrete_posting.py"
    "${SOURCE_DIR}/scripts/research_sae_m1540_latent_terms_reproduction.py"
    "${MODEL_PATH}/config.json"
    "${TEACHER_ROOT}/train.jsonl"
    "${TEACHER_ROOT}/validation.jsonl"
    "${DENSE_CACHE_DIR}/train.npz"
    "${DENSE_CACHE_DIR}/validation.npz"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1610B input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1610B output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
prepare_args=()
if [[ "${PREPARE_ONLY:-0}" == "1" ]]; then
    prepare_args=(--prepare-only)
fi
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
        scripts/train_m1610_contextual_token_source.py \
        --model-path "${MODEL_PATH}" \
        --train-data "${TEACHER_ROOT}/train.jsonl" \
        --validation-data "${TEACHER_ROOT}/validation.jsonl" \
        --dense-cache-dir "${DENSE_CACHE_DIR}" \
        --token-cache-dir "${TOKEN_CACHE_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --seed "${SEED:-1611}" \
        --train-limit "${TRAIN_LIMIT:-1000}" \
        --validation-limit "${VALIDATION_LIMIT:-250}" \
        --query-max-tokens "${QUERY_MAX_TOKENS:-16}" \
        --document-max-tokens "${DOCUMENT_MAX_TOKENS:-32}" \
        --keys "${ROUTER_KEYS:-2048}" \
        --query-topk "${QUERY_TOPK:-2}" \
        --document-topk "${DOCUMENT_TOPK:-2}" \
        --max-steps "${MAX_STEPS:-500}" \
        --batch-size "${BATCH_SIZE:-32}" \
        --learning-rate "${LEARNING_RATE:-0.0003}" \
        --logit-scale "${LOGIT_SCALE:-8.0}" \
        --temperature "${TEMPERATURE:-0.10}" \
        --margin "${MARGIN:-0.10}" \
        --lambda-margin "${LAMBDA_MARGIN:-0.50}" \
        --lambda-balance "${LAMBDA_BALANCE:-0.01}" \
        --lambda-activation "${LAMBDA_ACTIVATION:-0.0001}" \
        --lambda-anchor "${LAMBDA_ANCHOR:-0.01}" \
        --positive-window "${POSITIVE_WINDOW:-32}" \
        --negative-start "${NEGATIVE_START:-128}" \
        --eval-every "${EVAL_EVERY:-50}" \
        --read-ratios "${READ_RATIOS:-0.075,0.15}" \
        --kmeans-samples "${KMEANS_SAMPLES:-10000}" \
        --kmeans-steps "${KMEANS_STEPS:-3}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1610}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
        "${prepare_args[@]}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
