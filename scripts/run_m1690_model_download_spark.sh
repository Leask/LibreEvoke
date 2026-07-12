#!/usr/bin/env bash
set -euo pipefail

SOURCE_ROOT=${SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1/source}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/models}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}

mkdir -p "${OUTPUT_DIR}"

docker run --rm \
    --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_ROOT}" \
    "${IMAGE}" \
    python scripts/download_m1690_model_artifacts.py \
        --output-dir "${OUTPUT_DIR}"
