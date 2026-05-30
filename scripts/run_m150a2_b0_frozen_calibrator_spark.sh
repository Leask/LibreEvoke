#!/usr/bin/env bash

set -euo pipefail

RUN_NAME="${RUN_NAME:-bm25sae-m150a2-b0-frozen-calibrator-v1}"
SESSION_NAME="${SESSION_NAME:-bm25sae_m150a2_b0_frozen_calibrator}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/leask/psql_bm25s_sae}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
LOG_ROOT="${LOG_ROOT:-/home/huoju/leask/logs}"
CLEARML_ENV="${CLEARML_ENV:-/home/huoju/leask/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-/home/huoju/leask/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

STAGEA_RUN="${STAGEA_RUN:-bm25sae-m150a2-pplx16384k96-stagea-v1}"
STAGEA_CKPT="${STAGEA_CKPT:-$RUNS_ROOT/$STAGEA_RUN/bm25sae_stagea_best.pt}"

TRAIN_ROOT="${TRAIN_ROOT:-$RUNS_ROOT/m130-pplx-all-data-candidate-rows}"
EVAL_CORPUS_ROOT="${EVAL_CORPUS_ROOT:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
EVAL_STAGEA_RANKINGS="${EVAL_STAGEA_RANKINGS:-$RUNS_ROOT/$STAGEA_RUN-full-corpus-eval-doc64-q80/m110_full_corpus_rankings.jsonl}"
EVAL_CANDIDATE_ROOT="${EVAL_CANDIDATE_ROOT:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
FULL_EVAL_DIR="${FULL_EVAL_DIR:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval-doc64-q80}"

BM25_CACHE="${BM25_CACHE:-$EVAL_CORPUS_ROOT/bm25_index_cache.pkl}"
BM25_RANKINGS_CACHE="${BM25_RANKINGS_CACHE:-$RUNS_ROOT/bm25sae-m150a2-pplx16384k96-stageb-from-best-v1-dense-baseline/m110_full_corpus_rankings.jsonl}"

LOG_PATH="${LOG_PATH:-$LOG_ROOT/$SESSION_NAME.log}"

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME"

if [ ! -f "$CLEARML_ENV" ]; then
    echo "missing ClearML env file: $CLEARML_ENV" >&2
    exit 1
fi

source "$CLEARML_ENV"
CLEARML_API_HOST="${CLEARML_API_HOST:?missing CLEARML_API_HOST}"
CLEARML_WEB_HOST="${CLEARML_WEB_HOST:?missing CLEARML_WEB_HOST}"
CLEARML_FILES_HOST="${CLEARML_FILES_HOST:?missing CLEARML_FILES_HOST}"

if [ ! -f "$STAGEA_CKPT" ]; then
    echo "missing Stage A checkpoint: $STAGEA_CKPT" >&2
    exit 1
fi
if [ ! -f "$TRAIN_ROOT/candidate_rows.jsonl" ]; then
    echo "missing train candidate rows: $TRAIN_ROOT" >&2
    exit 1
fi
if [ ! -f "$EVAL_STAGEA_RANKINGS" ]; then
    echo "missing Stage A eval rankings: $EVAL_STAGEA_RANKINGS" >&2
    exit 1
fi

if [ ! -f "$EVAL_CANDIDATE_ROOT/candidate_rows.jsonl" ]; then
    python3 "$REPO_ROOT/scripts/research_sae_m130_build_pplx_candidate_rows.py" \
        --embedding-root "$EVAL_CORPUS_ROOT" \
        --rankings "$EVAL_STAGEA_RANKINGS" \
        --output-root "$EVAL_CANDIDATE_ROOT" \
        --candidate-k 120 \
        --source-top-k 200 \
        --split validation \
        --source-family m150a2_b0_eval_candidate_refresh \
        --teacher-dense-weight 0.4 \
        --teacher-fusion-rank-weight 0.2 \
        --teacher-bm25-rank-weight 0.1 \
        --teacher-bm25-sae-rank-weight 0.8 \
        --teacher-sae-rank-weight 0.2
fi

if [ -d "$OUTPUT_DIR" ]; then
    backup="${OUTPUT_DIR}.backup.$(date +%Y%m%d-%H%M%S)"
    echo "existing output directory moved to $backup"
    mv "$OUTPUT_DIR" "$backup"
fi
if [ -d "$FULL_EVAL_DIR" ]; then
    backup="${FULL_EVAL_DIR}.backup.$(date +%Y%m%d-%H%M%S)"
    echo "existing full eval directory moved to $backup"
    mv "$FULL_EVAL_DIR" "$backup"
fi

docker rm -f "$SESSION_NAME" >/dev/null 2>&1 || true

docker run --rm \
    --name "$SESSION_NAME" \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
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
        export CLEARML_CONFIG_FILE=/container-home/clearml.conf
        python3 -m pip install --quiet --user clearml
        export PATH=\"\$HOME/.local/bin:\$PATH\"
        export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
        python3 scripts/research_sae_m150_b0_frozen_calibrator.py \
            --train-root '$TRAIN_ROOT' \
            --eval-root '$EVAL_CANDIDATE_ROOT' \
            --output-dir '$OUTPUT_DIR' \
            --init-checkpoint '$STAGEA_CKPT' \
            --run-name '$RUN_NAME' \
            --candidate-k 80 \
            --n-features 16384 \
            --feature-k 96 \
            --steps 2500 \
            --batch-size 64 \
            --lr 1.0e-2 \
            --eval-every 100 \
            --device cuda \
            --clearml-project psql_bm25s_sae/M150 \
            --clearml-task-name '$RUN_NAME'
        python3 scripts/research_sae_m110_full_corpus_index_eval.py \
            --corpus-root '$EVAL_CORPUS_ROOT' \
            --checkpoint '$OUTPUT_DIR/bm25sae_b0_frozen_best.pt' \
            --output-dir '$FULL_EVAL_DIR' \
            --doc-active-k 64 \
            --query-active-k 80 \
            --device cuda \
            --bm25-cache '$BM25_CACHE' \
            --bm25-rankings-cache '$BM25_RANKINGS_CACHE' \
            --write-rankings
    " 2>&1 | tee "$LOG_PATH"

