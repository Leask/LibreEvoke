#!/usr/bin/env bash
set -euo pipefail

SOURCE="${SOURCE:?set SOURCE to legacy_first3 or cross_stratified3}"
case "${SOURCE}" in
    legacy_first3|cross_stratified3) ;;
    *)
        printf 'invalid M1670 source: %s\n' "${SOURCE}" >&2
        exit 64
        ;;
esac

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1670-score-spectrum-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1670-s1-${SOURCE}-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
DATA="${DATA:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco/train.jsonl}"
TEACHER_SURFACE="${TEACHER_SURFACE:-${RUN_ROOT}/runs/m1670-s0-score-spectrum-teacher-v1/teacher_scores.npz}"
SPARSE_MODEL_KEY="models--opensearch-project--opensearch-neural-sparse-encoding-v2-distill"
SPARSE_MODEL_ROOT="/home/huoju/leask/hf_cache/hub/${SPARSE_MODEL_KEY}"
SPARSE_REVISION="269e6638b2c4f648996691f6d751495285d8f330"
MODEL_PATH="${MODEL_PATH:-${SPARSE_MODEL_ROOT}/snapshots/${SPARSE_REVISION}}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/train_m1670_score_spectrum_branch.py"
    "${DATA}"
    "${TEACHER_SURFACE}"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1670 S1 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1670 output: %s\n' "${OUTPUT_DIR}" >&2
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
        scripts/train_m1670_score_spectrum_branch.py \
        --data "${DATA}" \
        --teacher-surface "${TEACHER_SURFACE}" \
        --model-path "${MODEL_PATH}" \
        --output-dir "${OUTPUT_DIR}" \
        --source "${SOURCE}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
