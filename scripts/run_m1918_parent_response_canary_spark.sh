#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=${REPO_DIR:-/home/huoju/leask/dev/ii42-m327-work}
RUN_DIR=${RUN_DIR:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
VENV=${VENV:-/runs/venv}
CLEARML_CONFIG_FILE=${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}
PARENT=${PARENT:?PARENT must be opensearch or m1914}
TEACHER_SURFACE=${TEACHER_SURFACE:-teacher-observability-s1b-scaled}
SEED=${SEED:-1918}
STEPS=${STEPS:-100}
BATCH_SIZE=${BATCH_SIZE:-1}
CANDIDATE_COUNT=${CANDIDATE_COUNT:-8}
LEARNING_RATE=${LEARNING_RATE:-1.0e-5}
PARENT_WEIGHT=${PARENT_WEIGHT:-1.0}
SUPPORT_WEIGHT=${SUPPORT_WEIGHT:-0.25}
PPLX_WEIGHT=${PPLX_WEIGHT:-0.25}
PAIRWISE_WEIGHT=${PAIRWISE_WEIGHT:-0.10}
DF_WEIGHT=${DF_WEIGHT:-0.01}
DF_REFRESH_STEPS=${DF_REFRESH_STEPS:-25}
DF_PROBE_DOCUMENTS=${DF_PROBE_DOCUMENTS:-256}
EVAL_STEPS=${EVAL_STEPS:-0,25,50,100}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-2}
RUN_TAG=${RUN_TAG:-seed${SEED}}

case "$PARENT" in
    opensearch)
        MODEL_PATH=/runs/models/opensearch-sparse-v2-distill
        ;;
    m1914)
        MODEL_PATH=/runs/models/granite-embedding-30m-sparse
        ;;
    *)
        printf 'invalid parent: %s\n' "$PARENT" >&2
        exit 64
        ;;
esac

if [[ ! -s "$CLEARML_CONFIG_FILE" ]]; then
    printf 'missing ClearML configuration: %s\n' "$CLEARML_CONFIG_FILE" >&2
    exit 66
fi

OUTPUT_DIR="/runs/parent-response-${PARENT}-${RUN_TAG}"
docker run --rm --gpus all --ipc=host \
    -v "$REPO_DIR:/workspace" \
    -v "$RUN_DIR:/runs" \
    -v "$CLEARML_CONFIG_FILE:/root/clearml.conf:ro" \
    -e CLEARML_CONFIG_FILE=/root/clearml.conf \
    -e CLEARML_API_HOST=${CLEARML_API_HOST:-http://100.116.110.26:8008} \
    -e CLEARML_WEB_HOST=${CLEARML_WEB_HOST:-http://100.116.110.26:8080} \
    -e CLEARML_FILES_HOST=${CLEARML_FILES_HOST:-http://100.116.110.26:8081} \
    -w /workspace \
    "$IMAGE" \
    "$VENV/bin/python" scripts/train_m1918_parent_response_canary.py \
        --parent "$PARENT" \
        --model-path "$MODEL_PATH" \
        --train-data "/runs/$TEACHER_SURFACE/train.teacher.jsonl" \
        --heldout-data "/runs/$TEACHER_SURFACE/heldout.teacher.jsonl" \
        --output-dir "$OUTPUT_DIR" \
        --steps "$STEPS" \
        --batch-size "$BATCH_SIZE" \
        --candidate-count "$CANDIDATE_COUNT" \
        --learning-rate "$LEARNING_RATE" \
        --parent-weight "$PARENT_WEIGHT" \
        --support-weight "$SUPPORT_WEIGHT" \
        --pplx-weight "$PPLX_WEIGHT" \
        --pairwise-weight "$PAIRWISE_WEIGHT" \
        --df-weight "$DF_WEIGHT" \
        --df-refresh-steps "$DF_REFRESH_STEPS" \
        --df-probe-documents "$DF_PROBE_DOCUMENTS" \
        --eval-steps "$EVAL_STEPS" \
        --eval-batch-size "$EVAL_BATCH_SIZE" \
        --seed "$SEED" \
        --device cuda \
        --clearml-task "m1918-${PARENT}-response-${RUN_TAG}"
