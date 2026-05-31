#!/usr/bin/env bash

set -euo pipefail

# C5 restarts Stage C from the cleaner normalized Stage-B checkpoint instead
# of continuing from C4. The goal is to rescue dense-hit/SAE-miss and
# BM25-weak positives under the same normalized fusion geometry used by the
# full-corpus evaluator.

export STAGE_B_RUN="${STAGE_B_RUN:-bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1}"
export STAGE_C_RUN="${STAGE_C_RUN:-bm25sae-m150-a1-c5-stagec-rescue-v1}"
export SESSION="${SESSION:-bm25sae_m150_a1_c5_stagec_rescue_v1}"
export CONTAINER="${CONTAINER:-$SESSION}"

# Build Stage-C rows from the deployment-shaped ranking surface. This keeps
# row generation honest about active clipping and high-DF pruning rather than
# training on an easier unpruned surface.
export STAGE_B_RANKING_DOC_ACTIVE_K="${STAGE_B_RANKING_DOC_ACTIVE_K:-96}"
export STAGE_B_RANKING_QUERY_ACTIVE_K="${STAGE_B_RANKING_QUERY_ACTIVE_K:-96}"
export STAGE_B_RANKING_MAX_DF_RATIO="${STAGE_B_RANKING_MAX_DF_RATIO:-0.12}"

# Evaluate the new checkpoint on the same candidate profile used by the
# current official BEIR C4 gate.
export STAGE_C_DOC_ACTIVE_K="${STAGE_C_DOC_ACTIVE_K:-96}"
export STAGE_C_QUERY_ACTIVE_K="${STAGE_C_QUERY_ACTIVE_K:-96}"
export STAGE_C_EVAL_MAX_DF_RATIO="${STAGE_C_EVAL_MAX_DF_RATIO:-0.12}"

# Give Stage C enough candidate width to see dense positives that C4 misses,
# while keeping the row small enough for stable GPU training.
export STAGE_C_CANDIDATE_K="${STAGE_C_CANDIDATE_K:-160}"
export STAGE_C_SOURCE_TOP_K="${STAGE_C_SOURCE_TOP_K:-300}"

# C5 should not mainly self-distill from the previous BM25+SAE endpoint. Dense
# and BM25+dense teachers expose semantic positives that the sparse path missed.
export STAGE_C_TEACHER_DENSE_WEIGHT="${STAGE_C_TEACHER_DENSE_WEIGHT:-0.70}"
export STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT:-0.65}"
export STAGE_C_TEACHER_BM25_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_RANK_WEIGHT:-0.05}"
export STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT:-0.20}"
export STAGE_C_TEACHER_SAE_RANK_WEIGHT="${STAGE_C_TEACHER_SAE_RANK_WEIGHT:-0.10}"

# Oversample categories that represent the official failure mode without using
# official test labels. Dense-miss rows are the closest training proxy for
# cqadupstack/fiqa/scidocs style failures.
export STAGE_C_KEEP_HARD_NEGATIVE_ORDER="${STAGE_C_KEEP_HARD_NEGATIVE_ORDER:-1}"
export STAGE_C_ROW_WEIGHT_DEFAULT="${STAGE_C_ROW_WEIGHT_DEFAULT:-1.0}"
export STAGE_C_ROW_WEIGHT_BM25_SAE_HIT="${STAGE_C_ROW_WEIGHT_BM25_SAE_HIT:-0.55}"
export STAGE_C_ROW_WEIGHT_DENSE_MISS="${STAGE_C_ROW_WEIGHT_DENSE_MISS:-3.0}"
export STAGE_C_ROW_WEIGHT_SCORE_LOW="${STAGE_C_ROW_WEIGHT_SCORE_LOW:-2.0}"
export STAGE_C_ROW_WEIGHT_NOT_RETRIEVED="${STAGE_C_ROW_WEIGHT_NOT_RETRIEVED:-1.5}"

export STAGE_C_STEPS="${STAGE_C_STEPS:-7000}"
export STAGE_C_BATCH_SIZE="${STAGE_C_BATCH_SIZE:-10}"
export STAGE_C_TRAIN_EXTRA_ARGS="${STAGE_C_TRAIN_EXTRA_ARGS:-\
--fusion-normalize-sae \
--weighted-row-sampling \
--loss-recall 1.2 \
--loss-multi-ce 0.9 \
--loss-teacher-kl 0.55 \
--loss-complement 0.65 \
--loss-scale-regularization 0.01 \
--target-sae-scale 1.0 \
--target-bm25-scale 0.5 \
--selection-hit-k 20 \
--selection-hit-weight 1.2 \
--selection-mrr-weight 0.8 \
--selection-scale-drift-weight 0.05}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run_m150_bm25sae_stage_c_spark.sh"
