#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
M1690_ROOT=${M1690_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1700-positive-curriculum-v1}
SOURCE_ROOT=${SOURCE_ROOT:-${RUN_ROOT}/source}
VENV=${VENV:-${M1690_ROOT}/venv}
RUN_NAME=${RUN_NAME:-m1700-ordering-cost-gate-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}
VALIDATION_DATA=${VALIDATION_DATA:-${M1690_ROOT}/runs/m1690-s0-smoke-materialized-v1/validation.parquet}
BASELINE_SUMMARY=${BASELINE_SUMMARY:-${M1690_ROOT}/runs/m1691-stored-cross-kd-v1/summary.json}
CANDIDATE_MODEL=${CANDIDATE_MODEL:?set CANDIDATE_MODEL to selected checkpoint}

required=(
    "${SOURCE_ROOT}/scripts/audit_m1700_ordering_cost_gate.py"
    "${SOURCE_ROOT}/scripts/train_m1690_paired_sparse_kd.py"
    "${SOURCE_ROOT}/scripts/audit_m1690_full_candidate_teacher.py"
    "${VALIDATION_DATA}"
    "${BASELINE_SUMMARY}"
    "${CANDIDATE_MODEL}/model.safetensors"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1700 ordering-gate input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1700 ordering output: %s\n' \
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
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/audit_m1700_ordering_cost_gate.py \
        --validation-data "${VALIDATION_DATA}" \
        --baseline-summary "${BASELINE_SUMMARY}" \
        --candidate-model "${CANDIDATE_MODEL}" \
        --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/candidate-scores.npz"
