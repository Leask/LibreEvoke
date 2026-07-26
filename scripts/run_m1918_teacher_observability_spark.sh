#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=${REPO_DIR:-/home/huoju/leask/dev/ii42-m327-work}
RUN_DIR=${RUN_DIR:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
VENV=${VENV:-/runs/venv}
TRAIN_LIMIT=${TRAIN_LIMIT:-512}
HELDOUT_LIMIT=${HELDOUT_LIMIT:-256}
OUTPUT_NAME=${OUTPUT_NAME:-teacher-observability-s1b-canary}
M1917_COMPLEMENTARITY_JSON=${M1917_COMPLEMENTARITY_JSON:-\
/workspace/runs/m1917_tri_parent_common_native_v1/\
m1917-parent-complementarity.json}

docker run --rm --gpus all --ipc=host \
    -v "$REPO_DIR:/workspace" \
    -v "$RUN_DIR:/runs" \
    -w /workspace \
    "$IMAGE" \
    "$VENV/bin/python" scripts/audit_m1918_teacher_observability.py \
        --data-dir /runs/data/rlhn_nq_hotpot_fever \
        --model-summary /runs/models/summary.json \
        --m1917-complementarity-json \
            "$M1917_COMPLEMENTARITY_JSON" \
        --opensearch-model /runs/models/opensearch-sparse-v2-distill \
        --granite-model /runs/models/granite-embedding-30m-sparse \
        --pplx-model /runs/models/pplx-embed-v1-0.6B \
        --output-dir "/runs/$OUTPUT_NAME" \
        --train-limit "$TRAIN_LIMIT" \
        --heldout-limit "$HELDOUT_LIMIT" \
        --sample-seed 1918 \
        --retrieval-k 32 \
        --union-k-per-route 8 \
        --device cuda
