#!/usr/bin/env bash

set -euo pipefail

RUN_NAME="${RUN_NAME:-bm25sae-pplx16384k96-stagea-v2}"
SESSION_NAME="${SESSION_NAME:-bm25sae_stagea_pplx16384k96}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/leask/psql_bm25s_sae}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
LOG_ROOT="${LOG_ROOT:-/home/huoju/leask/logs}"
CLEARML_ENV="${CLEARML_ENV:-/home/huoju/leask/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-/home/huoju/leask/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
LOG_PATH="${LOG_PATH:-$LOG_ROOT/$SESSION_NAME.log}"

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME"

if [ ! -f "$CLEARML_ENV" ]; then
    echo "missing ClearML env file: $CLEARML_ENV" >&2
    exit 1
fi

if [ -d "$OUTPUT_DIR" ]; then
    backup="${OUTPUT_DIR}.backup.$(date +%Y%m%d-%H%M%S)"
    echo "existing output directory moved to $backup"
    mv "$OUTPUT_DIR" "$backup"
fi
mkdir -p "$OUTPUT_DIR"

docker rm -f "$SESSION_NAME" >/dev/null 2>&1 || true

docker run --rm \
    --name "$SESSION_NAME" \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" \
    -e HOME=/container-home \
    -v "$CONTAINER_HOME:/container-home" \
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \
    -v "$REPO_ROOT:/workspace" \
    -v "$DIFFSAE_ROOT:/diffsae-codex" \
    -v "$RUNS_ROOT:$RUNS_ROOT" \
    -w /workspace \
    "$IMAGE" \
    bash -lc "
        set -euo pipefail
        source /clearml_env.sh
        python3 -m pip install --quiet --user clearml
        export PATH=\"\$HOME/.local/bin:\$PATH\"
        export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
        python3 scripts/research_sae_m130_bm25sae_stage_a_pretrain.py \
            --documents $RUNS_ROOT/m130-pplx-all-data-corpus/documents.jsonl \
            --queries $RUNS_ROOT/m130-pplx-all-data-corpus/queries.jsonl \
            --output-dir $OUTPUT_DIR \
            --run-name $RUN_NAME \
            --n-features 16384 \
            --feature-k 96 \
            --batch-size 384 \
            --epochs 3 \
            --expected-records 1198395 \
            --eval-every 250 \
            --save-every 500 \
            --topk-iters 24 \
            --device cuda \
            --clearml-project psql_bm25s_sae/M130 \
            --clearml-task-name $RUN_NAME
    " 2>&1 | tee "$LOG_PATH"
