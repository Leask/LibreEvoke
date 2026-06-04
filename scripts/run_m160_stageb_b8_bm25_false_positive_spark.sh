#!/usr/bin/env bash

set -euo pipefail

# B8 keeps the M160A Stage-A representation fixed and repairs Stage-B row
# construction. The important change from B7 is that the streaming builder
# exposes full-corpus BM25 false positives as supervised hard negatives, so
# the final BM25+SAE scorer learns complementarity instead of only dense
# neighborhood imitation.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_NAME="${RUN_NAME:-bm25sae-m160-stageb-b8-bm25falsepositive-v1}"
export SESSION="${SESSION:-bm25sae_m160_stageb_b8_bm25falsepositive_v1}"
export CONTAINER="${CONTAINER:-$SESSION}"
export LOG="${LOG:-/home/huoju/leask/logs/$SESSION.log}"

export STREAM_ROW_BUILDER="${STREAM_ROW_BUILDER:-scripts/research_sae_build_streaming_bm25_dense_qrels_rows.py}"
export REQUIRE_BM25_SCORES="${REQUIRE_BM25_SCORES:-1}"
export STREAM_BUILDER_DEVICE="${STREAM_BUILDER_DEVICE:-cpu}"

# Keep B7's official non-test large-corpus canary, but now each stream row
# contains dense, BM25, and BM25+dense source rankings.
if [ -z "${STREAM_TRAIN_SPECS:-}" ]; then
    export STREAM_TRAIN_SPECS="msmarco:train:1000,hotpotqa:train:1000"
    export STREAM_TRAIN_SPECS+=",fever:train:1000,dbpedia-entity:dev:1000"
fi
export STREAM_EVAL_SPECS="${STREAM_EVAL_SPECS:-msmarco:dev:300,hotpotqa:dev:300,fever:dev:300}"

export STEPS="${STEPS:-6000}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export LR="${LR:-2.5e-5}"
export ST_AFTER="${ST_AFTER:-100000}"
export CANDIDATE_K="${CANDIDATE_K:-192}"
export DENSE_TOP_K="${DENSE_TOP_K:-500}"
export BM25_TOP_K="${BM25_TOP_K:-500}"
export SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
export DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
export QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-96}"
export FEATURE_K="${FEATURE_K:-96}"
export RETRIEVAL_K="${RETRIEVAL_K:-100}"

# B8 should make SAE fix BM25 mistakes, not let BM25 dominate the teacher.
export INITIAL_SAE_SCALE="${INITIAL_SAE_SCALE:-1.0}"
export INITIAL_BM25_SCALE="${INITIAL_BM25_SCALE:-0.25}"
export TARGET_SAE_SCALE="${TARGET_SAE_SCALE:-1.0}"
export TARGET_BM25_SCALE="${TARGET_BM25_SCALE:-0.25}"
export FUSION_BM25_MODE="${FUSION_BM25_MODE:-residual}"

export LOSS_RECALL="${LOSS_RECALL:-1.35}"
export LOSS_SINGLE_CE="${LOSS_SINGLE_CE:-0.15}"
export LOSS_MULTI_CE="${LOSS_MULTI_CE:-1.10}"
export LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.20}"
export LOSS_COMPLEMENT="${LOSS_COMPLEMENT:-1.00}"
export LOSS_FINAL_HARD_PAIRWISE="${LOSS_FINAL_HARD_PAIRWISE:-1.10}"
export LOSS_SAE_HARD_PAIRWISE="${LOSS_SAE_HARD_PAIRWISE:-0.70}"
export LOSS_RECONSTRUCTION="${LOSS_RECONSTRUCTION:-0.02}"
export LOSS_SCALE_REGULARIZATION="${LOSS_SCALE_REGULARIZATION:-0.04}"
export HARD_PAIRWISE_TOP_NEGATIVES="${HARD_PAIRWISE_TOP_NEGATIVES:-96}"
export SELECTION_HIT_WEIGHT="${SELECTION_HIT_WEIGHT:-1.1}"
export SELECTION_MRR_WEIGHT="${SELECTION_MRR_WEIGHT:-1.4}"
export SELECTION_SCALE_DRIFT_WEIGHT="${SELECTION_SCALE_DRIFT_WEIGHT:-0.03}"

# Builder weights control which row categories get emphasized before training.
export BUILDER_TEACHER_DENSE_WEIGHT="${BUILDER_TEACHER_DENSE_WEIGHT:-1.0}"
export BUILDER_TEACHER_FUSION_RANK_WEIGHT="${BUILDER_TEACHER_FUSION_RANK_WEIGHT:-0.35}"
export BUILDER_TEACHER_BM25_RANK_WEIGHT="${BUILDER_TEACHER_BM25_RANK_WEIGHT:-0.0}"
export BUILDER_ROW_WEIGHT_BM25_HIT="${BUILDER_ROW_WEIGHT_BM25_HIT:-1.25}"
export BUILDER_ROW_WEIGHT_DENSE_HIT="${BUILDER_ROW_WEIGHT_DENSE_HIT:-3.0}"
export BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="${BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE:-5.0}"
export BUILDER_ROW_WEIGHT_NOT_RETRIEVED="${BUILDER_ROW_WEIGHT_NOT_RETRIEVED:-3.0}"

exec "$SCRIPT_DIR/run_m160_stageb_streaming_large_spark.sh"
