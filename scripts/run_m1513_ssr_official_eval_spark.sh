#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1513-ssr-grouped-canary-v1}"
MODEL_ROOT="${MODEL_ROOT:-${RUN_ROOT}/models/s2-frozen-1600steps}"
DATA_ROOT="${DATA_ROOT:-${RUN_ROOT}/data/official-eval}"
OUTPUT_NAME="${OUTPUT_NAME:-m1513_s2_official_initial_vs_final.json}"
ENCODE_BATCH_SIZE="${ENCODE_BATCH_SIZE:-16}"

test -f "${MODEL_ROOT}/initial/config.json"
test -f "${MODEL_ROOT}/final/config.json"

docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${RUN_ROOT}" \
    "${IMAGE}" \
    "${RUN_ROOT}/venv/bin/python" \
    external/evaluate_m1513_ssr_official.py \
    --ssr-root external/SSR \
    --data-root "${DATA_ROOT}" \
    --checkpoint "initial=${MODEL_ROOT}/initial" \
    --checkpoint "trained=${MODEL_ROOT}/final" \
    --dataset nfcorpus \
    --dataset scifact \
    --output "results/${OUTPUT_NAME}" \
    --device cuda:0 \
    --encode-batch-size "${ENCODE_BATCH_SIZE}" \
    --coarse-k 4 \
    --top-k 100
