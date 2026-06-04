#!/usr/bin/env bash

set -euo pipefail

# ii42 M160A C6-style full-surface run.
#
# This keeps the M160A Stage-A representation as the checkpoint and moves the
# successful C6 idea to the corrected M160/PPLX 1024-dimensional row contract:
# qrels positives, dense hits, BM25+dense ranks, score-low rows, and BM25 false
# positives. B8 remains useful as a data-surface lesson, not as the checkpoint.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_NAME="${RUN_NAME:-ii42-m160a-c6-style-fullsurface-v1}"
export SESSION="${SESSION:-ii42_m160a_c6_style_fullsurface_v1}"
export CONTAINER="${CONTAINER:-$SESSION}"
export LOG="${LOG:-/home/huoju/leask/logs/$SESSION.log}"

export STAGE_A_RUN="${STAGE_A_RUN:-bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1}"
export STAGE_A_CKPT="${STAGE_A_CKPT:-/home/huoju/leask/runs/$STAGE_A_RUN/bm25sae_stagea_latest.pt}"

# Reuse the validated exact current-surface rows for small/medium qrels, then
# add larger official non-test corpora through streaming BM25+dense rows.
export BASE_TRAIN_ROOTS="${BASE_TRAIN_ROOTS:-/home/huoju/leask/runs/bm25sae-m160-stageb-reset-b6-currentdeep-v1-candidate-rows}"
export BASE_EVAL_ROOTS="${BASE_EVAL_ROOTS:-/home/huoju/leask/runs/bm25sae-m160-stageb-reset-b6-currentdeep-v1-eval-candidate-rows}"

export STREAM_ROW_BUILDER="${STREAM_ROW_BUILDER:-scripts/research_sae_build_streaming_bm25_dense_qrels_rows.py}"
export REQUIRE_BM25_SCORES="${REQUIRE_BM25_SCORES:-1}"
export STREAM_BUILDER_DEVICE="${STREAM_BUILDER_DEVICE:-cuda}"

# Keep full corpus documents. The max values only cap supervised query rows.
# v1 deliberately expands B8 while remaining practical enough to debug.
if [ -z "${STREAM_TRAIN_SPECS:-}" ]; then
    export STREAM_TRAIN_SPECS="msmarco:train:3000,hotpotqa:train:3000"
    export STREAM_TRAIN_SPECS+=",fever:train:3000,dbpedia-entity:dev:3000"
fi
if [ -z "${STREAM_EVAL_SPECS:-}" ]; then
    export STREAM_EVAL_SPECS="msmarco:dev:500,hotpotqa:dev:500,fever:dev:500"
fi

export STEPS="${STEPS:-9000}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export LR="${LR:-2.0e-5}"
export ST_AFTER="${ST_AFTER:-100000}"
export CANDIDATE_K="${CANDIDATE_K:-192}"
export DENSE_TOP_K="${DENSE_TOP_K:-500}"
export BM25_TOP_K="${BM25_TOP_K:-500}"
export SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
export DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-1024}"
export QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-32}"
export FEATURE_K="${FEATURE_K:-96}"
export RETRIEVAL_K="${RETRIEVAL_K:-100}"
export MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
export BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-0.30}"
export FUSION_BM25_MODE="${FUSION_BM25_MODE:-residual}"

export INITIAL_SAE_SCALE="${INITIAL_SAE_SCALE:-1.0}"
export INITIAL_BM25_SCALE="${INITIAL_BM25_SCALE:-0.30}"
export TARGET_SAE_SCALE="${TARGET_SAE_SCALE:-1.0}"
export TARGET_BM25_SCALE="${TARGET_BM25_SCALE:-0.30}"

# C6-style: prioritize dense-miss and score-low repair, keep BM25 as a bounded
# complement, and avoid training the model to imitate its own weak BM25+SAE row.
export BUILDER_TEACHER_DENSE_WEIGHT="${BUILDER_TEACHER_DENSE_WEIGHT:-0.80}"
export BUILDER_TEACHER_FUSION_RANK_WEIGHT="${BUILDER_TEACHER_FUSION_RANK_WEIGHT:-0.75}"
export BUILDER_TEACHER_BM25_RANK_WEIGHT="${BUILDER_TEACHER_BM25_RANK_WEIGHT:-0.05}"
export BUILDER_ROW_WEIGHT_BM25_HIT="${BUILDER_ROW_WEIGHT_BM25_HIT:-0.45}"
export BUILDER_ROW_WEIGHT_DENSE_HIT="${BUILDER_ROW_WEIGHT_DENSE_HIT:-4.0}"
export BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="${BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE:-2.0}"
export BUILDER_ROW_WEIGHT_SCORE_LOW="${BUILDER_ROW_WEIGHT_SCORE_LOW:-2.5}"
export BUILDER_ROW_WEIGHT_NOT_RETRIEVED="${BUILDER_ROW_WEIGHT_NOT_RETRIEVED:-1.5}"

export LOSS_RECALL="${LOSS_RECALL:-1.35}"
export LOSS_SINGLE_CE="${LOSS_SINGLE_CE:-0.15}"
export LOSS_MULTI_CE="${LOSS_MULTI_CE:-1.00}"
export LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.65}"
export LOSS_COMPLEMENT="${LOSS_COMPLEMENT:-0.75}"
export LOSS_FINAL_HARD_PAIRWISE="${LOSS_FINAL_HARD_PAIRWISE:-0.80}"
export LOSS_SAE_HARD_PAIRWISE="${LOSS_SAE_HARD_PAIRWISE:-0.80}"
export LOSS_RECONSTRUCTION="${LOSS_RECONSTRUCTION:-0.02}"
export LOSS_K_BUDGET="${LOSS_K_BUDGET:-0.0}"
export LOSS_SCALE_REGULARIZATION="${LOSS_SCALE_REGULARIZATION:-0.03}"
export HARD_PAIRWISE_TOP_NEGATIVES="${HARD_PAIRWISE_TOP_NEGATIVES:-96}"
export SELECTION_HIT_K="${SELECTION_HIT_K:-20}"
export SELECTION_HIT_WEIGHT="${SELECTION_HIT_WEIGHT:-1.30}"
export SELECTION_MRR_WEIGHT="${SELECTION_MRR_WEIGHT:-0.80}"
export SELECTION_SCALE_DRIFT_WEIGHT="${SELECTION_SCALE_DRIFT_WEIGHT:-0.05}"

export CLEARML_PROJECT="${CLEARML_PROJECT:-ii42/M160}"
export CLEARML_TASK_NAME="${CLEARML_TASK_NAME:-$RUN_NAME}"

exec "$SCRIPT_DIR/run_m160_stageb_streaming_large_spark.sh"
