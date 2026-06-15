#!/usr/bin/env bash

set -euo pipefail

# M210 follow-up canary after the diffsae-codex review.
#
# The row surface and Stage-A checkpoint stay identical to the previous M210
# canary. This run only changes the Stage-B objective:
# - preserve a dense/BM25+dense head score surface;
# - suppress BM25/SAE high-rank non-qrel background candidates with margin;
# - keep the existing SAE-lost and BM25-false-positive losses enabled.
#
# No reranker teacher is used here.

RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"

export RUN_NAME="${RUN_NAME:-ii42-m210-scorehead-bgmargin-v1}"
export SESSION="${SESSION:-ii42_m210_scorehead_bgmargin_v1}"
export CONTAINER="${CONTAINER:-$SESSION}"
export LOG="${LOG:-/home/huoju/leask/logs/$SESSION.log}"
export CLEARML_PROJECT="${CLEARML_PROJECT:-ii42_sae/M210}"
export CLEARML_TASK_NAME="${CLEARML_TASK_NAME:-$RUN_NAME}"

export MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/ii42-m190-replay-actual-beir15-pplx1024}"
export STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/ii42-m190-m150a1-replay-stagea-v1/bm25sae_stagea_best.pt}"

export REUSE_EXISTING_ROWS="${REUSE_EXISTING_ROWS:-1}"
export TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/ii42-m210-m190a-fullsurface-stageb-canary-v1-candidate-rows}"
export EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/ii42-m210-m190a-fullsurface-stageb-canary-v1-eval-candidate-rows}"
export OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
export FULL_EVAL_DIR="${FULL_EVAL_DIR:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval}"
export RUN_CONTINUITY_EVAL="${RUN_CONTINUITY_EVAL:-0}"

export BASE_TRAIN_ROOTS="${BASE_TRAIN_ROOTS:-none}"
export BASE_EVAL_ROOTS="${BASE_EVAL_ROOTS:-none}"
export STREAM_ROW_BUILDER="${STREAM_ROW_BUILDER:-scripts/research_sae_build_streaming_bm25_dense_sae_qrels_rows.py}"

export CANDIDATE_K="${CANDIDATE_K:-192}"
export DENSE_TOP_K="${DENSE_TOP_K:-500}"
export BM25_TOP_K="${BM25_TOP_K:-500}"
export SAE_TOP_K="${SAE_TOP_K:-500}"
export SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
export DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
export QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-96}"
export FEATURE_K="${FEATURE_K:-96}"
export RETRIEVAL_K="${RETRIEVAL_K:-100}"
export MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
export BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-0.30}"
export SAE_DOC_ACTIVE_K="${SAE_DOC_ACTIVE_K:-64}"
export SAE_QUERY_ACTIVE_K="${SAE_QUERY_ACTIVE_K:-80}"

export STEPS="${STEPS:-2000}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export LR="${LR:-2.0e-5}"
export ST_AFTER="${ST_AFTER:-1200}"
export FUSION_BM25_MODE="${FUSION_BM25_MODE:-residual}"
export INITIAL_SAE_SCALE="${INITIAL_SAE_SCALE:-1.0}"
export INITIAL_BM25_SCALE="${INITIAL_BM25_SCALE:-0.30}"
export TARGET_SAE_SCALE="${TARGET_SAE_SCALE:-1.0}"
export TARGET_BM25_SCALE="${TARGET_BM25_SCALE:-0.30}"

export LOSS_RECALL="${LOSS_RECALL:-1.20}"
export LOSS_SINGLE_CE="${LOSS_SINGLE_CE:-0.10}"
export LOSS_MULTI_CE="${LOSS_MULTI_CE:-0.85}"
export LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.20}"
export LOSS_COMPLEMENT="${LOSS_COMPLEMENT:-0.55}"
export LOSS_FINAL_HARD_PAIRWISE="${LOSS_FINAL_HARD_PAIRWISE:-0.65}"
export LOSS_SAE_HARD_PAIRWISE="${LOSS_SAE_HARD_PAIRWISE:-0.40}"
export LOSS_ROW_WEIGHTED_ADMISSION="${LOSS_ROW_WEIGHTED_ADMISSION:-0.85}"
export LOSS_BM25_FALSE_POSITIVE="${LOSS_BM25_FALSE_POSITIVE:-0.35}"
export LOSS_SAE_LOST_PRESERVATION="${LOSS_SAE_LOST_PRESERVATION:-0.85}"
export LOSS_RECONSTRUCTION="${LOSS_RECONSTRUCTION:-0.02}"
export LOSS_K_BUDGET="${LOSS_K_BUDGET:-0.0}"
export LOSS_SCALE_REGULARIZATION="${LOSS_SCALE_REGULARIZATION:-0.03}"
export HARD_PAIRWISE_TOP_NEGATIVES="${HARD_PAIRWISE_TOP_NEGATIVES:-48}"

export LOSS_HEAD_SCORE_DISTILL="${LOSS_HEAD_SCORE_DISTILL:-0.12}"
export HEAD_SCORE_SOURCE="${HEAD_SCORE_SOURCE:-dense}"
export HEAD_SCORE_TOP_K="${HEAD_SCORE_TOP_K:-20}"
export HEAD_SCORE_TEMPERATURE="${HEAD_SCORE_TEMPERATURE:-0.75}"
export LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN="${LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN:-0.25}"
export BACKGROUND_NEGATIVE_SOURCE="${BACKGROUND_NEGATIVE_SOURCE:-bm25_or_sae}"
export BACKGROUND_FALSE_POSITIVE_TOP_K="${BACKGROUND_FALSE_POSITIVE_TOP_K:-100}"
export BACKGROUND_FALSE_POSITIVE_MARGIN="${BACKGROUND_FALSE_POSITIVE_MARGIN:-0.04}"

export SELECTION_HIT_K="${SELECTION_HIT_K:-20}"
export SELECTION_HIT_WEIGHT="${SELECTION_HIT_WEIGHT:-1.0}"
export SELECTION_MRR_WEIGHT="${SELECTION_MRR_WEIGHT:-1.4}"
export SELECTION_SCALE_DRIFT_WEIGHT="${SELECTION_SCALE_DRIFT_WEIGHT:-0.03}"

exec "$(dirname "$0")/run_m160_stageb_streaming_large_spark.sh"
