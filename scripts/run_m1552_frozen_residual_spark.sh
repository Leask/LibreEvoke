#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs}"
WORK_ROOT="${WORK_ROOT:-$RUN_ROOT/ii42-m1552-work-v1}"
DATA_ROOT="${DATA_ROOT:-$RUN_ROOT/ii42-m1552-data-full3-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_ROOT/ii42-m1552-dual-bilinear-full3-v1}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"
MODE="${MODE:-dual_bilinear}"
HIDDEN_DIMS="${HIDDEN_DIMS:-32}"
ACTIVE_DIMS="${ACTIVE_DIMS:-32}"
EPOCHS="${EPOCHS:-40}"
PATIENCE="${PATIENCE:-8}"
TASK_NAME="${TASK_NAME:-m1552b-dual-bilinear-full3-r32}"

mkdir -p "$OUTPUT_ROOT"
if [[ -e "$OUTPUT_ROOT/run" ]]; then
    echo "output already exists: $OUTPUT_ROOT/run" >&2
    exit 2
fi

docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v "$WORK_ROOT:/workspace:ro" \
    -v "$DATA_ROOT:/data:ro" \
    -v "$OUTPUT_ROOT:/output" \
    -v "$CLEARML_CONFIG_FILE:/container-home/clearml.conf:ro" \
    -e CLEARML_CONFIG_FILE=/container-home/clearml.conf \
    -e CLEARML_API_HOST=http://100.116.110.26:8008 \
    -e CLEARML_WEB_HOST=http://100.116.110.26:8080 \
    -e CLEARML_FILES_HOST=http://100.116.110.26:8081 \
    "$IMAGE" \
    bash -lc "
        python3 -m pip install --quiet clearml
        python3 /workspace/train_m1552_frozen_lexical_residual.py \
            --data-root /data \
            --output-dir /output/run \
            --mode '$MODE' \
            --hidden-dims '$HIDDEN_DIMS' \
            --active-dims '$ACTIVE_DIMS' \
            --train-candidates 64 \
            --batch-size 32 \
            --epochs '$EPOCHS' \
            --patience '$PATIENCE' \
            --learning-rate 0.001 \
            --weight-decay 0.001 \
            --device cuda \
            --clearml-project II42/M1552 \
            --clearml-task '$TASK_NAME'
    "
