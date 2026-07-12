#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1}
SOURCE_ROOT=${SOURCE_ROOT:-${RUN_ROOT}/source}
VENV=${VENV:-${RUN_ROOT}/venv}
STAGE=${STAGE:-canary}
ROW_LIMIT=${ROW_LIMIT:-64}
RUN_NAME=${RUN_NAME:-m1690-s1-${STAGE}-${ROW_LIMIT}-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}
DATA=${DATA:-${RUN_ROOT}/runs/m1690-s0-smoke-materialized-v1/validation.parquet}
MODEL_ROOT=${MODEL_ROOT:-${RUN_ROOT}/models}
ARTIFACT_SUMMARY=${ARTIFACT_SUMMARY:-${MODEL_ROOT}/summary.json}
CLEARML_CONFIG_FILE=${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}

required=(
    "${SOURCE_ROOT}/scripts/audit_m1690_full_candidate_teacher.py"
    "${DATA}"
    "${ARTIFACT_SUMMARY}"
    "${MODEL_ROOT}/sparse-v2-distill/model.safetensors"
    "${MODEL_ROOT}/sparse-v1/model.safetensors"
    "${MODEL_ROOT}/gte-large-en-v1.5/model.safetensors"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1690 teacher input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1690 container venv: %s\n' "${VENV}/bin/python" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1690 teacher output: %s\n' \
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
        scripts/audit_m1690_full_candidate_teacher.py \
        --data "${DATA}" \
        --artifact-summary "${ARTIFACT_SUMMARY}" \
        --student-model-path "${MODEL_ROOT}/sparse-v2-distill" \
        --dense-teacher-path "${MODEL_ROOT}/gte-large-en-v1.5" \
        --sparse-teacher-path "${MODEL_ROOT}/sparse-v1" \
        --output-dir "${OUTPUT_DIR}" \
        --stage "${STAGE}" \
        --row-limit "${ROW_LIMIT}" \
        --dense-batch-size "${DENSE_BATCH_SIZE:-32}" \
        --sparse-batch-size "${SPARSE_BATCH_SIZE:-4}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/teacher_scores.npz"
