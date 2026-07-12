#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1820-pplx-joint-router-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1820-s0-signal-seed1820}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
CACHE_DIR="${CACHE_DIR:-${RUN_ROOT}/cache/pplx-msmarco-v1}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--perplexity-ai--pplx-embed-v1-0.6B/snapshots/2c4d510dd4a732063c31a0f70193e35067b51fd8}"
TEACHER_ROOT="${TEACHER_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco}"

required=(
    "${SOURCE_DIR}/scripts/train_m1820_pplx_joint_token_router.py"
    "${SOURCE_DIR}/scripts/audit_m1800_token_routed_payload.py"
    "${SOURCE_DIR}/scripts/audit_m1811_citadel_learned_routing.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_discrete_posting.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
    "${TEACHER_ROOT}/train.jsonl"
    "${TEACHER_ROOT}/validation.jsonl"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1820 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1820 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -v "${PYDEPS}:/deps:ro" \
    -e "PYTHONPATH=${SOURCE_DIR}/scripts:/deps" \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    -e HF_HOME=/home/huoju/leask/hf_cache \
    -w "${SOURCE_DIR}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/train_m1820_pplx_joint_token_router.py \
        --model-path "${MODEL_PATH}" \
        --train-data "${TEACHER_ROOT}/train.jsonl" \
        --validation-data "${TEACHER_ROOT}/validation.jsonl" \
        --cache-dir "${CACHE_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --phase "${PHASE:-signal}" \
        --device "${DEVICE:-cuda}" \
        --seed "${SEED:-1820}" \
        --train-limit "${TRAIN_LIMIT:-512}" \
        --validation-limit "${VALIDATION_LIMIT:-128}" \
        --query-max-tokens "${QUERY_MAX_TOKENS:-16}" \
        --document-max-tokens "${DOCUMENT_MAX_TOKENS:-64}" \
        --encode-batch-size "${ENCODE_BATCH_SIZE:-8}" \
        --candidates "${CANDIDATES:-16}" \
        --teacher-top "${TEACHER_TOP:-12}" \
        --router-keys "${ROUTER_KEYS:-4096}" \
        --payload-dims "${PAYLOAD_DIMS:-32}" \
        --query-topk "${QUERY_TOPK:-1}" \
        --document-topk "${DOCUMENT_TOPK:-5}" \
        --steps "${STEPS:-400}" \
        --batch-size "${BATCH_SIZE:-4}" \
        --learning-rate "${LEARNING_RATE:-0.0002}" \
        --assignment-temperature "${ASSIGNMENT_TEMPERATURE:-0.10}" \
        --lambda-balance "${LAMBDA_BALANCE:-0.0}" \
        --lambda-global-load "${LAMBDA_GLOBAL_LOAD:-0.0}" \
        --max-df-target "${MAX_DF_TARGET:-0.05}" \
        --milestones "${MILESTONES:-10,25,50,100,200,400}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1820}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/checkpoint-selected.pt"
