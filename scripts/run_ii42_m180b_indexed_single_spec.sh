#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat >&2 <<'EOF'
Usage:
  run_ii42_m180b_indexed_single_spec.sh SPLIT DATASET QREL_SPLIT MAX_QUERIES POOL_SIZE

Environment:
  WORK_ROOT          Root for indexed task outputs.
  BEIR_ROOT          Official BEIR root.
  MATERIALIZED_ROOT  Materialized PPLX corpus root.
  STAGE_A_CKPT       Stage-A checkpoint path.
  DIFFSAE_DIR        diffsae-codex checkout.
  DEVICE             cuda, mps, or cpu. Default: cuda.
  TOP_K              Rankings top-k. Default: 500.
  CANDIDATE_K        Row candidate k. Default: 192.
  SOURCE_TOP_K       Source rankings top-k. Default: 500.
EOF
}

if [ "$#" -ne 5 ]; then
    usage
    exit 2
fi

SPLIT="$1"
DATASET="$2"
QREL_SPLIT="$3"
MAX_QUERIES="$4"
POOL_SIZE="$5"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

WORK_ROOT="${WORK_ROOT:?WORK_ROOT is required}"
BEIR_ROOT="${BEIR_ROOT:?BEIR_ROOT is required}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:?MATERIALIZED_ROOT is required}"
STAGE_A_CKPT="${STAGE_A_CKPT:?STAGE_A_CKPT is required}"
DIFFSAE_DIR="${DIFFSAE_DIR:?DIFFSAE_DIR is required}"

DEVICE="${DEVICE:-cuda}"
TOP_K="${TOP_K:-500}"
CANDIDATE_K="${CANDIDATE_K:-192}"
SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
SAE_DOC_BATCH_SIZE="${SAE_DOC_BATCH_SIZE:-4096}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SAE_DOC_ACTIVE_K="${SAE_DOC_ACTIVE_K:-96}"
SAE_QUERY_ACTIVE_K="${SAE_QUERY_ACTIVE_K:-96}"
SAE_MAX_DF_RATIO="${SAE_MAX_DF_RATIO:-1.0}"
BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-0.30}"
SEED="${SEED:-1609}"
RUN_NAME="${RUN_NAME:-ii42-m180b-indexed-m150c6-v1}"

BUILDER_TEACHER_DENSE_WEIGHT="${BUILDER_TEACHER_DENSE_WEIGHT:-0.80}"
BUILDER_TEACHER_FUSION_RANK_WEIGHT="${BUILDER_TEACHER_FUSION_RANK_WEIGHT:-0.75}"
BUILDER_TEACHER_BM25_RANK_WEIGHT="${BUILDER_TEACHER_BM25_RANK_WEIGHT:-0.05}"
BUILDER_TEACHER_SAE_RANK_WEIGHT="${BUILDER_TEACHER_SAE_RANK_WEIGHT:-0.0}"
BUILDER_ROW_WEIGHT_BM25_SAE_HIT="${BUILDER_ROW_WEIGHT_BM25_SAE_HIT:-1.25}"
BUILDER_ROW_WEIGHT_SAE_LOST="${BUILDER_ROW_WEIGHT_SAE_LOST:-4.0}"
BUILDER_ROW_WEIGHT_BM25_LOST="${BUILDER_ROW_WEIGHT_BM25_LOST:-2.5}"
BUILDER_ROW_WEIGHT_DENSE_GAP="${BUILDER_ROW_WEIGHT_DENSE_GAP:-4.0}"
BUILDER_ROW_WEIGHT_RANK_REGRESSION="${BUILDER_ROW_WEIGHT_RANK_REGRESSION:-4.0}"
BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="${BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE:-2.0}"
BUILDER_ROW_WEIGHT_NOT_RETRIEVED="${BUILDER_ROW_WEIGHT_NOT_RETRIEVED:-1.5}"
BUILDER_RANK_REGRESSION_ANCHOR_TOP_K="${BUILDER_RANK_REGRESSION_ANCHOR_TOP_K:-50}"
BUILDER_RANK_REGRESSION_MARGIN="${BUILDER_RANK_REGRESSION_MARGIN:-12}"

safe_name() {
    printf '%s_%s_%s_max%s_pool%s' "$SPLIT" "$DATASET" "$QREL_SPLIT" \
        "$MAX_QUERIES" "$POOL_SIZE" | tr '/:' '__'
}

SAFE="$(safe_name)"
ROOT="$WORK_ROOT/$SPLIT/$SAFE"
WORK="$ROOT/work"
EVAL_ROOT="$ROOT/eval"
ROWS="$ROOT/rows"

if [ -s "$ROWS/candidate_rows.jsonl" ] &&
    [ -s "$ROWS/indexed_stageb_rows_summary.json" ]; then
    echo "reuse indexed rows $SAFE"
    exit 0
fi

mkdir -p "$ROOT"
export PYTHONPATH="$REPO_DIR/scripts:$DIFFSAE_DIR/src:${PYTHONPATH:-}"

python3 "$REPO_DIR/scripts/research_sae_prepare_indexed_stageb_root.py" \
    --beir-root "$BEIR_ROOT" \
    --materialized-root "$MATERIALIZED_ROOT" \
    --dataset "$DATASET" \
    --qrel-split "$QREL_SPLIT" \
    --output-root "$WORK" \
    --max-queries "$MAX_QUERIES" \
    --query-pool-size "$POOL_SIZE" \
    --query-selection-mode random \
    --seed "$SEED" \
    --expected-dim 1024 \
    --validate-qrel-docs

read -r SAE_WEIGHT BM25_WEIGHT < <(
    python3 "$REPO_DIR/scripts/research_sae_checkpoint_scales.py" \
        "$STAGE_A_CKPT"
)

python3 "$REPO_DIR/scripts/research_sae_m110_streaming_full_corpus_eval.py" \
    --corpus-root "$WORK" \
    --checkpoint "$STAGE_A_CKPT" \
    --output-dir "$EVAL_ROOT" \
    --write-rankings \
    --score-fusion-sae-weight "$SAE_WEIGHT" \
    --score-fusion-bm25-weight "$BM25_WEIGHT" \
    --doc-active-k "$SAE_DOC_ACTIVE_K" \
    --query-active-k "$SAE_QUERY_ACTIVE_K" \
    --max-df-ratio "$SAE_MAX_DF_RATIO" \
    --top-k "$TOP_K" \
    --query-batch-size "$QUERY_BATCH_SIZE" \
    --doc-batch-size "$DOC_BATCH_SIZE" \
    --sae-doc-batch-size "$SAE_DOC_BATCH_SIZE" \
    --bm25-max-df-ratio "$BM25_MAX_DF_RATIO" \
    --device "$DEVICE"

python3 "$REPO_DIR/scripts/research_sae_build_indexed_bm25_dense_sae_rows.py" \
    --corpus-root "$WORK" \
    --rankings "$EVAL_ROOT/m110_full_corpus_rankings.jsonl" \
    --output-root "$ROWS" \
    --candidate-k "$CANDIDATE_K" \
    --source-top-k "$SOURCE_TOP_K" \
    --max-rows "$MAX_QUERIES" \
    --seed "$SEED" \
    --split "$SPLIT" \
    --source-family "$RUN_NAME:$SPLIT:$DATASET:$QREL_SPLIT" \
    --teacher-dense-weight "$BUILDER_TEACHER_DENSE_WEIGHT" \
    --teacher-fusion-rank-weight "$BUILDER_TEACHER_FUSION_RANK_WEIGHT" \
    --teacher-bm25-rank-weight "$BUILDER_TEACHER_BM25_RANK_WEIGHT" \
    --teacher-sae-rank-weight "$BUILDER_TEACHER_SAE_RANK_WEIGHT" \
    --row-weight-bm25-sae-hit "$BUILDER_ROW_WEIGHT_BM25_SAE_HIT" \
    --row-weight-sae-lost "$BUILDER_ROW_WEIGHT_SAE_LOST" \
    --row-weight-bm25-lost "$BUILDER_ROW_WEIGHT_BM25_LOST" \
    --row-weight-dense-gap "$BUILDER_ROW_WEIGHT_DENSE_GAP" \
    --row-weight-rank-regression "$BUILDER_ROW_WEIGHT_RANK_REGRESSION" \
    --row-weight-bm25-false-positive \
        "$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE" \
    --row-weight-not-retrieved "$BUILDER_ROW_WEIGHT_NOT_RETRIEVED" \
    --rank-regression-anchor-top-k \
        "$BUILDER_RANK_REGRESSION_ANCHOR_TOP_K" \
    --rank-regression-margin "$BUILDER_RANK_REGRESSION_MARGIN"

