#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1}
SOURCE_ROOT=${SOURCE_ROOT:-${RUN_ROOT}/source}
VENV=${VENV:-${RUN_ROOT}/venv}
BRANCH=${BRANCH:?set BRANCH to stored_cross_kd or ensemble_kd}
RUN_NAME=${RUN_NAME:-m1690-s2a-${BRANCH}-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}
DATA=${DATA:-${RUN_ROOT}/runs/m1690-s2a-stratified-teacher-v1/train.parquet}
VALIDATION_DATA=${VALIDATION_DATA:-${RUN_ROOT}/runs/m1690-s0-smoke-materialized-v1/validation.parquet}
MODEL_PATH=${MODEL_PATH:-${RUN_ROOT}/models/sparse-v2-distill}
CLEARML_CONFIG_FILE=${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}

required=(
    "${SOURCE_ROOT}/scripts/train_m1690_paired_sparse_kd.py"
    "${SOURCE_ROOT}/scripts/audit_m1690_full_candidate_teacher.py"
    "${DATA}"
    "${VALIDATION_DATA}"
    "${MODEL_PATH}/model.safetensors"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1690 S2A input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1690 container venv: %s\n' "${VENV}/bin/python" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1690 S2A output: %s\n' \
        "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${RUN_ROOT}/logs"
log_path="${RUN_ROOT}/logs/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_ROOT}" \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    -e HF_HOME="${RUN_ROOT}/hf_cache" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/train_m1690_paired_sparse_kd.py \
        --data "${DATA}" \
        --validation-data "${VALIDATION_DATA}" \
        --model-path "${MODEL_PATH}" \
        --output-dir "${OUTPUT_DIR}" \
        --branch "${BRANCH}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/step-zero-scores.npz"
