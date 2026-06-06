#!/usr/bin/env bash

set -euo pipefail

RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1}
BEIR_ROOT=${BEIR_ROOT:-/home/huoju/leask/data/beir_official}
MATERIALIZED_ROOT=${MATERIALIZED_ROOT:-/home/huoju/leask/runs/m150-beir-full-pplx}
CHECKPOINT=${CHECKPOINT:-/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt}
DIFFSAE_DIR=${DIFFSAE_DIR:-/home/huoju/leask/diffsae-codex}
DATASETS=${DATASETS:-"scifact nfcorpus"}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
REMOTE_SSH=${REMOTE_SSH:-192.168.100.11}
REMOTE_QUERY_ROOT=${REMOTE_QUERY_ROOT:-/home/huoju/leask/runs/ii42-m160a-c6-fixed-policy-official-beir-v1}
QUERY_SOURCE_ROOT=${QUERY_SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1}
ALLOW_REMOTE_QUERY_COPY=${ALLOW_REMOTE_QUERY_COPY:-0}

DOC_ACTIVE_K=${DOC_ACTIVE_K:-96}
QUERY_ACTIVE_K=${QUERY_ACTIVE_K:-96}
MAX_DF_RATIO=${MAX_DF_RATIO:-0.12}
EVAL_DOC_BATCH_SIZE=${EVAL_DOC_BATCH_SIZE:-2048}
EVAL_QUERY_BATCH_SIZE=${EVAL_QUERY_BATCH_SIZE:-64}

if [ ! -f "$CHECKPOINT" ]; then
    echo "missing checkpoint: $CHECKPOINT" >&2
    exit 1
fi
if [ ! -d "$DIFFSAE_DIR/src/diffsae" ]; then
    echo "missing diffsae source: $DIFFSAE_DIR/src/diffsae" >&2
    exit 1
fi

mkdir -p "$RUN_ROOT"

for DATASET in $DATASETS; do
    WORK_ROOT="$RUN_ROOT/all-test/$DATASET"
    SOURCE_ROOT="$MATERIALIZED_ROOT/$DATASET"
    QREL_PREFIX="beir15:$DATASET:d:"
    CONTAINER="ii42_m160a_next_beir_local_${DATASET//[^A-Za-z0-9_]/_}"

    echo "== $(date -Is) prepare $DATASET =="
    mkdir -p "$WORK_ROOT"
    python3 scripts/research_sae_prepare_official_beir_dataset.py \
        --beir-root "$BEIR_ROOT" \
        --dataset "$DATASET" \
        --output-root "$WORK_ROOT" \
        --split-name all-test \
        --qrel-doc-id-prefix "$QREL_PREFIX"

    if [ ! -s "$SOURCE_ROOT/documents.jsonl" ]; then
        echo "missing materialized documents: $SOURCE_ROOT/documents.jsonl" >&2
        exit 1
    fi
    ln -f "$SOURCE_ROOT/documents.jsonl" "$WORK_ROOT/documents.jsonl" \
        || ln -sf "$SOURCE_ROOT/documents.jsonl" "$WORK_ROOT/documents.jsonl"

    if [ -s "$SOURCE_ROOT/bm25_index_cache.pkl" ]; then
        ln -f "$SOURCE_ROOT/bm25_index_cache.pkl" "$WORK_ROOT/bm25_index_cache.pkl" \
            || ln -sf "$SOURCE_ROOT/bm25_index_cache.pkl" "$WORK_ROOT/bm25_index_cache.pkl"
    fi

    if [ ! -s "$WORK_ROOT/queries.jsonl" ] \
        && [ -s "$QUERY_SOURCE_ROOT/all-test/$DATASET/queries.jsonl" ]; then
        ln -f "$QUERY_SOURCE_ROOT/all-test/$DATASET/queries.jsonl" "$WORK_ROOT/queries.jsonl" \
            || ln -sf "$QUERY_SOURCE_ROOT/all-test/$DATASET/queries.jsonl" "$WORK_ROOT/queries.jsonl"
    fi

    if [ ! -s "$WORK_ROOT/queries.jsonl" ] && [ "$ALLOW_REMOTE_QUERY_COPY" = "1" ]; then
        echo "copy official query embeddings for $DATASET from $REMOTE_SSH"
        rsync -av \
            "$REMOTE_SSH:$REMOTE_QUERY_ROOT/all-test/$DATASET/queries.jsonl" \
            "$WORK_ROOT/queries.jsonl"
    fi
    if [ ! -s "$WORK_ROOT/queries.jsonl" ]; then
        echo "missing query embeddings: $WORK_ROOT/queries.jsonl" >&2
        exit 1
    fi

    echo "== $(date -Is) eval $DATASET =="
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    docker run --rm \
        --name "$CONTAINER" \
        --gpus all \
        --shm-size 8g \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -v "$PWD:/workspace" \
        -v "$DIFFSAE_DIR:/diffsae-codex" \
        -v /home/huoju/leask:/home/huoju/leask \
        -w /workspace \
        "$IMAGE" \
        bash -lc "
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py '$CHECKPOINT'
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
    --corpus-root '$WORK_ROOT' \
    --checkpoint '$CHECKPOINT' \
    --output-dir '$WORK_ROOT/eval' \
    --write-rankings \
    --bm25-cache '$WORK_ROOT/bm25_index_cache.pkl' \
    --score-fusion-sae-weight \"\$SAE_WEIGHT\" \
    --score-fusion-bm25-weight \"\$BM25_WEIGHT\" \
    --doc-active-k '$DOC_ACTIVE_K' \
    --query-active-k '$QUERY_ACTIVE_K' \
    --max-df-ratio '$MAX_DF_RATIO' \
    --query-batch-size '$EVAL_QUERY_BATCH_SIZE' \
    --doc-batch-size '$EVAL_DOC_BATCH_SIZE' \
    --device cuda
"
    echo "== $(date -Is) done $DATASET =="
done
