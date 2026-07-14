#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=${REPO_DIR:-/home/huoju/leask/dev/ii42-m327-work}
RUN_DIR=${RUN_DIR:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
HF_CACHE=${HF_CACHE:-/home/huoju/leask/hf_cache}

mkdir -p "$RUN_DIR/models" "$RUN_DIR/logs" "$HF_CACHE"

docker run --rm \
    --ipc=host \
    -v "$REPO_DIR:/workspace" \
    -v "$RUN_DIR:/runs" \
    -v "$HF_CACHE:/root/.cache/huggingface" \
    -w /workspace \
    "$IMAGE" \
    python scripts/prepare_m1918_model_artifacts.py \
        --output-dir /runs/models
