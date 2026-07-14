#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=${REPO_DIR:-/home/huoju/leask/dev/ii42-m327-work}
RUN_DIR=${RUN_DIR:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
HF_CACHE=${HF_CACHE:-/home/huoju/leask/hf_cache}

mkdir -p "$RUN_DIR/data" "$RUN_DIR/logs" "$HF_CACHE"

docker run --rm \
    --ipc=host \
    -v "$REPO_DIR:/workspace" \
    -v "$RUN_DIR:/runs" \
    -v "$HF_CACHE:/root/.cache/huggingface" \
    -w /workspace \
    "$IMAGE" \
    python scripts/prepare_m1918_rlhn_public_pilot.py \
        --output-dir /runs/data/rlhn_nq_hotpot_fever \
        --dataset-id rlhn/rlhn-400K \
        --dataset-revision 6286889b5d2c389e466a1b7bb922d28dbd2ade5a \
        --subsets fever,hotpotqa,nq \
        --heldout-fraction 0.1 \
        --split-seed 1918 \
        --max-negatives 15
