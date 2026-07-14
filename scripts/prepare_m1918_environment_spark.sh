#!/usr/bin/env bash
set -euo pipefail

IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_DIR=${RUN_DIR:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1}
VENV=${VENV:-$RUN_DIR/venv}

mkdir -p "$RUN_DIR"
if [[ ! -e "$VENV/bin/python" ]]; then
    docker run --rm \
        -v /home/huoju/leask:/home/huoju/leask \
        "$IMAGE" \
        python -m venv --system-site-packages "$VENV"
fi

docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    "$IMAGE" \
    "$VENV/bin/python" -m pip install \
        --disable-pip-version-check \
        'clearml==2.1.10' \
        'einops==0.8.2' \
        'transformers==5.3.0'

docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    "$IMAGE" \
    "$VENV/bin/python" -m pip freeze \
    > "$RUN_DIR/environment.freeze.txt"
sha256sum "$RUN_DIR/environment.freeze.txt" \
    > "$RUN_DIR/environment.freeze.sha256"

docker run --rm --gpus all --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    "$IMAGE" \
    "$VENV/bin/python" -c \
        'import clearml, scipy, torch, transformers; print(clearml.__version__); print(scipy.__version__); print(torch.__version__); print(transformers.__version__); print(torch.cuda.is_available())'
