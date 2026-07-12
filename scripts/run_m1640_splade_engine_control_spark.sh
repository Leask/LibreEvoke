#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1640-splade-control-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
CACHE_DIR="${CACHE_DIR:-${RUN_ROOT}/cache}"
RUN_NAME="${RUN_NAME:-m1640a-fiqa-shared-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
MODEL_ID="${MODEL_ID:-naver/splade-v3-distilbert}"
MODEL_CACHE_KEY="${MODEL_ID//\//--}"
MODEL_ROOT="${MODEL_ROOT:-/home/huoju/leask/hf_cache/hub/models--${MODEL_CACHE_KEY}}"
MODEL_REVISION="${MODEL_REVISION:-2db06b86d65e316e2ca9907aa1aa8be6f8c4e739}"
MODEL_PATH="${MODEL_PATH:-${MODEL_ROOT}/snapshots/${MODEL_REVISION}}"
MODEL_WEIGHTS="${MODEL_PATH}/model.safetensors"
if [[ ! -s "${MODEL_WEIGHTS}" ]]; then
    MODEL_WEIGHTS="${MODEL_PATH}/pytorch_model.bin"
fi
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/data/psql_bm25s_sae_beir15_shared}"
REFERENCE_ROOT="${REFERENCE_ROOT:-/home/huoju/leask/runs/ii42-m1520-ursi-v1/references}"
DENSE_CACHE_DIR="${DENSE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m1630-exact-sparse-engine-v1/cache}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/research_sae_m1640_splade_engine_control.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_WEIGHTS}"
    "${DATA_ROOT}/fiqa/documents.jsonl"
    "${REFERENCE_ROOT}/fiqa/quality_qrels.json"
)
if [[ -n "${CHECKPOINT:-}" ]]; then
    required+=("${CHECKPOINT}")
fi
if [[ "${ENGINE_ONLY:-0}" != '1' ]]; then
    required+=("${DENSE_CACHE_DIR}/fiqa.npz")
fi
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1640 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1640 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
extra_args=()
if [[ "${ENGINE_ONLY:-0}" == '1' ]]; then
    extra_args+=(--engine-only)
fi
if [[ -n "${CHECKPOINT:-}" ]]; then
    extra_args+=(--checkpoint "${CHECKPOINT}")
fi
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
        scripts/research_sae_m1640_splade_engine_control.py \
        --model-path "${MODEL_PATH}" \
        --model-id "${MODEL_ID}" \
        --model-revision "${MODEL_REVISION}" \
        --data-root "${DATA_ROOT}" \
        --reference-root "${REFERENCE_ROOT}" \
        --dense-cache-dir "${DENSE_CACHE_DIR}" \
        --cache-dir "${CACHE_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --datasets "${DATASETS:-fiqa}" \
        --document-batch-size "${DOCUMENT_BATCH_SIZE:-4}" \
        --query-batch-size "${QUERY_BATCH_SIZE:-16}" \
        --block-size "${BLOCK_SIZE:-64}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1640}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
        "${extra_args[@]}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
