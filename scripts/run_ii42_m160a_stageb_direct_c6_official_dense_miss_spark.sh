#!/usr/bin/env bash

set -euo pipefail

# ii42 M160A exact C6 replay.
#
# The previous full-surface run proved the data pipeline, but it mixed broad
# Stage-B and C6-style correction into one training surface and regressed the
# continuity full-corpus gate. This wrapper keeps the historical C6 recipe
# intact, but swaps the initializer to the strongest clean M160A broad Stage-B
# checkpoint.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export REPO_DIR="${REPO_DIR:-/home/huoju/leask/psql_bm25s_sae}"
export STAGE_B_RUN="${STAGE_B_RUN:-bm25sae-m160a-latest-stageb-direct-v1}"
export STAGE_C_RUN="${STAGE_C_RUN:-ii42-m160a-stageb-direct-c6-official-dense-miss-v1}"
export SESSION="${SESSION:-ii42_m160a_stageb_direct_c6_official_dense_miss_v1}"
export CONTAINER="${CONTAINER:-$SESSION}"
export LOG="${LOG:-/home/huoju/leask/logs/$SESSION.log}"

# Strict C6 non-test qrel surface. Do not add test qrels here.
export TRAIN_SPECS="${TRAIN_SPECS:-fiqa:train,nfcorpus:train,scifact:train}"
export EVAL_SPECS="${EVAL_SPECS:-fiqa:dev,nfcorpus:dev,quora:dev}"

export STAGE_C_STEPS="${STAGE_C_STEPS:-9000}"
export STAGE_C_BATCH_SIZE="${STAGE_C_BATCH_SIZE:-10}"
export STAGE_C_CANDIDATE_K="${STAGE_C_CANDIDATE_K:-160}"
export STAGE_C_SOURCE_TOP_K="${STAGE_C_SOURCE_TOP_K:-300}"
export STAGE_C_DOC_ACTIVE_K="${STAGE_C_DOC_ACTIVE_K:-96}"
export STAGE_C_QUERY_ACTIVE_K="${STAGE_C_QUERY_ACTIVE_K:-96}"
export STAGE_C_MAX_DF_RATIO="${STAGE_C_MAX_DF_RATIO:-0.12}"

export STAGE_C_TEACHER_DENSE_WEIGHT="${STAGE_C_TEACHER_DENSE_WEIGHT:-0.80}"
export STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT:-0.75}"
export STAGE_C_TEACHER_BM25_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_RANK_WEIGHT:-0.05}"
export STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT:-0.15}"
export STAGE_C_TEACHER_SAE_RANK_WEIGHT="${STAGE_C_TEACHER_SAE_RANK_WEIGHT:-0.10}"

export STAGE_C_ROW_WEIGHT_DEFAULT="${STAGE_C_ROW_WEIGHT_DEFAULT:-1.0}"
export STAGE_C_ROW_WEIGHT_BM25_SAE_HIT="${STAGE_C_ROW_WEIGHT_BM25_SAE_HIT:-0.45}"
export STAGE_C_ROW_WEIGHT_DENSE_MISS="${STAGE_C_ROW_WEIGHT_DENSE_MISS:-4.0}"
export STAGE_C_ROW_WEIGHT_SCORE_LOW="${STAGE_C_ROW_WEIGHT_SCORE_LOW:-2.5}"
export STAGE_C_ROW_WEIGHT_NOT_RETRIEVED="${STAGE_C_ROW_WEIGHT_NOT_RETRIEVED:-1.5}"

export STAGE_C_CLEARML_PROJECT="${STAGE_C_CLEARML_PROJECT:-ii42/M160}"
export STAGE_C_CLEARML_TASK_NAME="${STAGE_C_CLEARML_TASK_NAME:-$STAGE_C_RUN}"

exec "$SCRIPT_DIR/run_m150_a1_c6_official_dense_miss_spark.sh"
