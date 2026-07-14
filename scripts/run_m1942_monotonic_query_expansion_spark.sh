#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/huoju/leask/dev/ii42-m327-work}"
SOURCE_DIR="${SOURCE_DIR:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/huoju/leask/runs/ii42-m1942-query-expansion-v1}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
SEED="${SEED:-1942}"
RUN_TAG="${RUN_TAG:-seed${SEED}}"

if [[ ! -s "${CLEARML_CONFIG_FILE}" ]]; then
    printf 'missing ClearML configuration: %s\n' "${CLEARML_CONFIG_FILE}" >&2
    exit 66
fi

mkdir -p "${OUTPUT_ROOT}"

docker run --rm --gpus all --ipc=host \
    -v "${REPO_DIR}:/workspace" \
    -v "${SOURCE_DIR}:/source:ro" \
    -v "${OUTPUT_ROOT}:/output" \
    -v "${CLEARML_CONFIG_FILE}:/root/clearml.conf:ro" \
    -e CLEARML_CONFIG_FILE=/root/clearml.conf \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    -w /workspace \
    "${IMAGE}" \
    /source/venv/bin/python scripts/train_m1942_monotonic_query_expansion.py \
        --model-path /source/models/granite-embedding-30m-sparse \
        --train-data \
        /source/teacher-observability-s1b-scaled/train.teacher.jsonl \
        --heldout-data \
        /source/teacher-observability-s1b-scaled/heldout.teacher.jsonl \
        --output-dir "/output/${RUN_TAG}" \
        --seed "${SEED}" \
        --clearml-task "m1942-monotonic-query-expansion-${RUN_TAG}"
