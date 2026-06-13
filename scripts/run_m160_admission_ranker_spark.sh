#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
IMAGE="${IMAGE:-leask/psql-bm25s-sae:pytorch26.03}"

ROOT="${ROOT:-$RUNS_ROOT/ii42-m160a-c6-fixed-policy-official-beir-v1}"
SPLIT="${SPLIT:-all-test}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/ii42-m160a-c6-admission-ranker-fullrows-v1}"
EPOCHS="${EPOCHS:-220}"
LR="${LR:-0.12}"
L2="${L2:-0.00075}"
MAX_TRAIN_ROWS_PER_FOLD="${MAX_TRAIN_ROWS_PER_FOLD:-0}"

ssh "$SPARK_HOST" \
    REPO_DIR="$REPO_DIR" \
    RUNS_ROOT="$RUNS_ROOT" \
    IMAGE="$IMAGE" \
    ROOT="$ROOT" \
    SPLIT="$SPLIT" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    EPOCHS="$EPOCHS" \
    LR="$LR" \
    L2="$L2" \
    MAX_TRAIN_ROWS_PER_FOLD="$MAX_TRAIN_ROWS_PER_FOLD" \
    bash -s <<'REMOTE'
set -euo pipefail

if [ ! -f "$REPO_DIR/scripts/research_sae_m160_admission_ranker.py" ]; then
    echo "missing admission ranker script in $REPO_DIR" >&2
    exit 1
fi

args=(
    python3 scripts/research_sae_m160_admission_ranker.py
    --root "/runs/${ROOT#"$RUNS_ROOT"/}"
    --split "$SPLIT"
    --output-dir "/runs/${OUTPUT_DIR#"$RUNS_ROOT"/}"
    --epochs "$EPOCHS"
    --lr "$LR"
    --l2 "$L2"
)

if [ "$MAX_TRAIN_ROWS_PER_FOLD" -gt 0 ]; then
    args+=(--max-train-rows-per-fold "$MAX_TRAIN_ROWS_PER_FOLD")
fi

mkdir -p "$(dirname "$OUTPUT_DIR")"
docker run --rm \
    -v "$REPO_DIR:/workspace" \
    -v "$RUNS_ROOT:/runs" \
    -w /workspace \
    "$IMAGE" \
    "${args[@]}"
REMOTE
