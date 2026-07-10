#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1513-ssr-grouped-canary-v1}"
MODEL_ROOT="${MODEL_ROOT:-${RUN_ROOT}/models/s1-paper-aligned-200steps}"
OUTPUT_NAME="${OUTPUT_NAME:-m1513_s1_initial_vs_final.json}"
VALIDATION_PATH="${VALIDATION_PATH:-data/msmarco/passage/hard_negatives/validation.jsonl}"
LIMIT="${LIMIT:-1000}"
ENCODE_BATCH_SIZE="${ENCODE_BATCH_SIZE:-32}"

docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${RUN_ROOT}" \
    "${IMAGE}" \
    "${RUN_ROOT}/venv/bin/python" \
    external/evaluate_m1513_ssr_canary.py \
    --ssr-root external/SSR \
    --validation-path "${VALIDATION_PATH}" \
    --checkpoint "initial=${MODEL_ROOT}/initial" \
    --checkpoint "trained=${MODEL_ROOT}/final" \
    --output "results/${OUTPUT_NAME}" \
    --device cuda:0 \
    --encode-batch-size "${ENCODE_BATCH_SIZE}" \
    --limit "${LIMIT}"
