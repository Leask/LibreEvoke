#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
M1690_ROOT=${M1690_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1}
M1700_ROOT=${M1700_ROOT:-/home/huoju/leask/runs/ii42-m1700-positive-curriculum-v1}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1701-listwise-hard-negative-v1}
SOURCE_ROOT=${SOURCE_ROOT:-${RUN_ROOT}/source}
VENV=${VENV:-${M1690_ROOT}/venv}
RUN_NAME=${RUN_NAME:-m1701-cross-teacher-2048-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}
DATA=${DATA:-${M1700_ROOT}/data/rlhn-msmarco-4096-v1/hard-negatives.parquet}
STUDENT_MODEL=${STUDENT_MODEL:-${M1690_ROOT}/models/sparse-v2-distill}
TEACHER_MODEL=${TEACHER_MODEL:-${RUN_ROOT}/models/ms-marco-MiniLM-L6-v2}
TEACHER_REVISION=${TEACHER_REVISION:-c5ee24cb16019beea0893ab7796b1df96625c6b8}
TEACHER_KIND=${TEACHER_KIND:-sequence_classifier}
ROWS=${ROWS:-2048}
TEACHER_BATCH_SIZE=${TEACHER_BATCH_SIZE:-256}

teacher_weights="${TEACHER_MODEL}/model.safetensors"
if [[ "${TEACHER_KIND}" == 'rankt5' ]]; then
    teacher_weights="${TEACHER_MODEL}/pytorch_model.bin.index.json"
fi

required=(
    "${SOURCE_ROOT}/scripts/materialize_m1701_cross_teacher.py"
    "${SOURCE_ROOT}/scripts/train_m1690_paired_sparse_kd.py"
    "${DATA}"
    "${STUDENT_MODEL}/model.safetensors"
    "${teacher_weights}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1701 teacher input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1701 teacher output: %s\n' \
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
        scripts/materialize_m1701_cross_teacher.py \
        --data "${DATA}" \
        --student-model "${STUDENT_MODEL}" \
        --teacher-model "${TEACHER_MODEL}" \
        --teacher-revision "${TEACHER_REVISION}" \
        --teacher-kind "${TEACHER_KIND}" \
        --rows "${ROWS}" \
        --teacher-batch-size "${TEACHER_BATCH_SIZE}" \
        --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
test -s "${OUTPUT_DIR}/teacher-all.parquet"
test -s "${OUTPUT_DIR}/teacher-eligible.parquet"
