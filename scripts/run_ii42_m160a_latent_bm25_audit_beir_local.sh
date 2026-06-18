#!/usr/bin/env bash

set -euo pipefail

DATASETS=${DATASETS:-"scifact nfcorpus trec-covid"}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m160a-latent-bm25-audit-v1/beir-b2-broad-step12000-local}
SOURCE_ROOT=${SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1/all-test}
CHECKPOINT=${CHECKPOINT:-/home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt}
DIFFSAE_DIR=${DIFFSAE_DIR:-/home/huoju/leask/diffsae-codex}

DOC_ACTIVE_K=${DOC_ACTIVE_K:-96}
QUERY_ACTIVE_K=${QUERY_ACTIVE_K:-96}
MAX_DF_RATIO=${MAX_DF_RATIO:-0.12}
TOP_K=${TOP_K:-100}
DEVICE=${DEVICE:-cuda}
SPARSE_INDEX_BACKEND=${SPARSE_INDEX_BACKEND:-auto}
BM25_ACTIVATION_TRANSFORMS=${BM25_ACTIVATION_TRANSFORMS:-"raw"}
HEAD_PRUNE_FRACS=${HEAD_PRUNE_FRACS:-"0.001 0.01"}

export PYTHONPATH="/workspace/scripts:/diffsae-codex/src:${PYTHONPATH:-}"

for DATASET in $DATASETS; do
    ROOT="$SOURCE_ROOT/$DATASET"
    OUT="$RUN_ROOT/$DATASET"
    echo "== $(date -Is) audit $DATASET =="
    python3 scripts/research_sae_m160_latent_bm25_audit.py \
        --corpus-root "$ROOT" \
        --checkpoint "$CHECKPOINT" \
        --baseline-eval-json "$ROOT/eval/m110_full_corpus_index_eval.json" \
        --baseline-rankings "$ROOT/eval/m110_full_corpus_rankings.jsonl" \
        --output-dir "$OUT" \
        --doc-active-k "$DOC_ACTIVE_K" \
        --query-active-k "$QUERY_ACTIVE_K" \
        --max-df-ratio "$MAX_DF_RATIO" \
        --top-k "$TOP_K" \
        --bm25-activation-transforms $BM25_ACTIVATION_TRANSFORMS \
        --head-prune-fracs $HEAD_PRUNE_FRACS \
        --sparse-index-backend "$SPARSE_INDEX_BACKEND" \
        --device "$DEVICE"
    echo "== $(date -Is) done $DATASET =="
done
