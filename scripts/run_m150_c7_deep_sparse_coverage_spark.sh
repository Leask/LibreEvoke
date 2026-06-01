#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-huoju@100.123.2.95}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
REPO_DIR=${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}
DIFFSAE_DIR=${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}
RUNS_ROOT=${RUNS_ROOT:-$REMOTE_ROOT/runs}
IMAGE=${IMAGE:-leask/psql-bm25s-sae:pytorch26.03}

DATASET=${DATASET:-cqadupstack}
SOURCE_RUN=${SOURCE_RUN:-bm25sae-m150-a1-c7-official-gate-v1}
RUN_NAME=${RUN_NAME:-bm25sae-m150-c7-deep-sparse-coverage-v1}
SPLIT_NAME=${SPLIT_NAME:-all-test}
SESSION=${SESSION:-m150_c7_deep_sparse_$DATASET}
CONTAINER=${CONTAINER:-m150_c7_deep_sparse_$DATASET}
LOG=${LOG:-$REMOTE_ROOT/logs/${RUN_NAME}_${DATASET}.log}

CORPUS_ROOT=${CORPUS_ROOT:-$RUNS_ROOT/$SOURCE_RUN/$SPLIT_NAME/$DATASET}
CHECKPOINT=${CHECKPOINT:-$RUNS_ROOT/bm25sae-m150-a1-c6-official-dense-miss-v1/bm25sae_stageb_best.pt}
OUTPUT_DIR=${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME/$SPLIT_NAME/$DATASET}
BASELINE_RANKINGS=${BASELINE_RANKINGS:-$CORPUS_ROOT/eval/m110_full_corpus_rankings.jsonl}

TOP_K=${TOP_K:-1000}
MAX_QUERIES=${MAX_QUERIES:-0}
QUERY_SAMPLE_SEED=${QUERY_SAMPLE_SEED:-1507}
DOC_ACTIVE_K=${DOC_ACTIVE_K:-96}
QUERY_ACTIVE_K=${QUERY_ACTIVE_K:-96}
MAX_DF_RATIO=${MAX_DF_RATIO:-0.12}
DOC_BATCH_SIZE=${DOC_BATCH_SIZE:-2048}
QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE:-64}

ssh "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    DIFFSAE_DIR="$DIFFSAE_DIR" \
    CORPUS_ROOT="$CORPUS_ROOT" \
    CHECKPOINT="$CHECKPOINT" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    BASELINE_RANKINGS="$BASELINE_RANKINGS" \
    SESSION="$SESSION" \
    CONTAINER="$CONTAINER" \
    LOG="$LOG" \
    IMAGE="$IMAGE" \
    TOP_K="$TOP_K" \
    MAX_QUERIES="$MAX_QUERIES" \
    QUERY_SAMPLE_SEED="$QUERY_SAMPLE_SEED" \
    DOC_ACTIVE_K="$DOC_ACTIVE_K" \
    QUERY_ACTIVE_K="$QUERY_ACTIVE_K" \
    MAX_DF_RATIO="$MAX_DF_RATIO" \
    DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
    QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$REMOTE_ROOT/logs" "$REMOTE_ROOT/tmp" "$OUTPUT_DIR"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

tmux new-session -d -s "$SESSION" \
    "docker run --rm \
        --name '$CONTAINER' \
        --gpus all \
        --shm-size 8g \
        -e 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True' \
        -e 'CORPUS_ROOT=$CORPUS_ROOT' \
        -e 'CHECKPOINT=$CHECKPOINT' \
        -e 'OUTPUT_DIR=$OUTPUT_DIR' \
        -e 'BASELINE_RANKINGS=$BASELINE_RANKINGS' \
        -e 'TOP_K=$TOP_K' \
        -e 'MAX_QUERIES=$MAX_QUERIES' \
        -e 'QUERY_SAMPLE_SEED=$QUERY_SAMPLE_SEED' \
        -e 'DOC_ACTIVE_K=$DOC_ACTIVE_K' \
        -e 'QUERY_ACTIVE_K=$QUERY_ACTIVE_K' \
        -e 'MAX_DF_RATIO=$MAX_DF_RATIO' \
        -e 'DOC_BATCH_SIZE=$DOC_BATCH_SIZE' \
        -e 'QUERY_BATCH_SIZE=$QUERY_BATCH_SIZE' \
        -v '$REPO_DIR:/workspace' \
        -v '$DIFFSAE_DIR:/diffsae-codex' \
        -v '$REMOTE_ROOT:$REMOTE_ROOT' \
        -w /workspace \
        '$IMAGE' \
        bash -lc '
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
python3 scripts/research_sae_m150_deep_sparse_coverage.py \
    --corpus-root \"$CORPUS_ROOT\" \
    --checkpoint \"$CHECKPOINT\" \
    --output-dir \"$OUTPUT_DIR\" \
    --baseline-rankings \"$BASELINE_RANKINGS\" \
    --top-k \"$TOP_K\" \
    --max-queries \"$MAX_QUERIES\" \
    --query-sample-seed \"$QUERY_SAMPLE_SEED\" \
    --doc-active-k \"$DOC_ACTIVE_K\" \
    --query-active-k \"$QUERY_ACTIVE_K\" \
    --max-df-ratio \"$MAX_DF_RATIO\" \
    --doc-batch-size \"$DOC_BATCH_SIZE\" \
    --query-batch-size \"$QUERY_BATCH_SIZE\" \
    --device cuda
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG; output=$OUTPUT_DIR"
REMOTE
