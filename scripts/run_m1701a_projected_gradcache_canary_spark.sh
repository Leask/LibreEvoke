#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
M1690_ROOT=${M1690_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1701-listwise-hard-negative-v1}
SOURCE_ROOT=${SOURCE_ROOT:-${RUN_ROOT}/source}
VENV=${VENV:-${M1690_ROOT}/venv}
CLEARML_CONFIG_FILE=${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}
RUN_NAME=${RUN_NAME:-m1701a-projected-gradcache-canary-v1}
CLEARML_PROJECT=${CLEARML_PROJECT:-II42/M1701}
CLEARML_TASK=${CLEARML_TASK:-m1701a-s1-projected-gradcache-canary}
TEACHER_RUN=${TEACHER_RUN:-m1701-rankt5-teacher-2048-v1}
TEACHER_ROOT=${TEACHER_ROOT:-${RUN_ROOT}/runs/${TEACHER_RUN}}
TEACHER_DATA=${TEACHER_DATA:-${TEACHER_ROOT}/teacher-eligible.parquet}
TEACHER_SUMMARY=${TEACHER_SUMMARY:-${TEACHER_ROOT}/summary.json}
GRADIENT_AUDIT=${GRADIENT_AUDIT:-${RUN_ROOT}/runs/m1701a-scale-adapted-gradient-audit-v1/summary.json}
MODEL_PATH=${MODEL_PATH:-${M1690_ROOT}/models/sparse-v2-distill}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}

required=(
    "${SOURCE_ROOT}/scripts/audit_m1701_objective_gradients.py"
    "${SOURCE_ROOT}/scripts/audit_m1701a_scale_adapted_objective.py"
    "${SOURCE_ROOT}/scripts/train_m1700_gradcache_canary.py"
    "${SOURCE_ROOT}/scripts/train_m1701a_projected_gradcache_canary.py"
    "${TEACHER_DATA}"
    "${TEACHER_SUMMARY}"
    "${GRADIENT_AUDIT}"
    "${MODEL_PATH}/model.safetensors"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1701A canary input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1701A output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${RUN_ROOT}/logs"
log_path="${RUN_ROOT}/logs/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -e CLEARML_API_HOST=http://100.116.110.26:8008 \
    -e CLEARML_WEB_HOST=http://100.116.110.26:8080 \
    -e CLEARML_FILES_HOST=http://100.116.110.26:8081 \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_ROOT}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/train_m1701a_projected_gradcache_canary.py \
        --teacher-data "${TEACHER_DATA}" \
        --teacher-summary "${TEACHER_SUMMARY}" \
        --gradient-audit "${GRADIENT_AUDIT}" \
        --model-path "${MODEL_PATH}" \
        --output-dir "${OUTPUT_DIR}" \
        --clearml-project "${CLEARML_PROJECT}" \
        --clearml-task "${CLEARML_TASK}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/checkpoint-step4/model.safetensors"
