#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1710-score-decomposable-v1}
SOURCE_ROOT=${SOURCE_ROOT:-${RUN_ROOT}/source}
TRAIN_CACHE=${TRAIN_CACHE:-${RUN_ROOT}/inputs/train.npz}
VALIDATION_CACHE=${VALIDATION_CACHE:-${RUN_ROOT}/inputs/validation.npz}
CODEBOOK=${CODEBOOK:-${RUN_ROOT}/inputs/codebook-initial.pt}
RUN_NAME=${RUN_NAME:-m1710a-score-decomposable-heldout-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}
LOG_DIR=${LOG_DIR:-${RUN_ROOT}/logs}

required=(
    "${SOURCE_ROOT}/scripts/audit_m1710_score_decomposable_posting.py"
    "${TRAIN_CACHE}"
    "${VALIDATION_CACHE}"
    "${CODEBOOK}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1710 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1710 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
docker run --rm \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_ROOT}" \
    -e CLEARML_CONFIG_FILE=/home/huoju/leask/clearml.conf \
    -e CLEARML_API_HOST=http://100.116.110.26:8008 \
    -e CLEARML_WEB_HOST=http://100.116.110.26:8080 \
    -e CLEARML_FILES_HOST=http://100.116.110.26:8081 \
    "${IMAGE}" \
    python scripts/audit_m1710_score_decomposable_posting.py \
        --train-cache "${TRAIN_CACHE}" \
        --validation-cache "${VALIDATION_CACHE}" \
        --codebook-checkpoint "${CODEBOOK}" \
        --output-dir "${OUTPUT_DIR}" \
        --clearml-task "${RUN_NAME}" \
        2>&1 | tee "${LOG_DIR}/${RUN_NAME}.log"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/residual-codebooks.npz"
