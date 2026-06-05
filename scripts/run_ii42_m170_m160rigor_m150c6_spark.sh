#!/usr/bin/env bash

set -euo pipefail

# ii42 M170 v1.
#
# M170 combines the clean M160A/PPLX representation path with the successful
# M150 C6 training target. It starts from M160A Stage A, rebuilds strict
# full-corpus BM25/dense/SAE/qrels rows, and refuses legacy dimensions or
# train/test leakage through the shared Stage-B preflight.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
STAGE_A_RUN="${STAGE_A_RUN:-bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1}"
SSH_CONNECT_TIMEOUT="${SSH_CONNECT_TIMEOUT:-10}"
SSH_OPTS=(-o "ConnectTimeout=$SSH_CONNECT_TIMEOUT" -o BatchMode=yes)

DEFAULT_BEST="$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_best.pt"
DEFAULT_LATEST="$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_latest.pt"

if [ -z "${STAGE_A_CKPT:-}" ]; then
    if ssh "${SSH_OPTS[@]}" "$SPARK_HOST" test -f "$DEFAULT_BEST"; then
        export STAGE_A_CKPT="$DEFAULT_BEST"
    else
        export STAGE_A_CKPT="$DEFAULT_LATEST"
    fi
fi

export RUN_NAME="${RUN_NAME:-ii42-m170-m160rigor-m150c6-v1}"
export SESSION="${SESSION:-ii42_m170_m160rigor_m150c6_v1}"
export CONTAINER="${CONTAINER:-$SESSION}"
export LOG="${LOG:-$REMOTE_ROOT/logs/$SESSION.log}"

# M170 rebuilds rows instead of inheriting B8/B12. Reuse can be enabled only
# manually after the exact same row contract has been preflighted.
export BASE_TRAIN_ROOTS="${BASE_TRAIN_ROOTS:-none}"
export BASE_EVAL_ROOTS="${BASE_EVAL_ROOTS:-none}"
export REUSE_EXISTING_ROWS="${REUSE_EXISTING_ROWS:-0}"

export STREAM_ROW_BUILDER="${STREAM_ROW_BUILDER:-scripts/research_sae_build_streaming_bm25_dense_sae_qrels_rows.py}"
export REQUIRE_BM25_SCORES="${REQUIRE_BM25_SCORES:-1}"
export REQUIRE_SAE_SOURCE="${REQUIRE_SAE_SOURCE:-1}"
export STREAM_BUILDER_DEVICE="${STREAM_BUILDER_DEVICE:-cuda}"

# Documents are always full-corpus. The final fields are query-pool sizes used
# to score more queries before keeping the hardest supervised rows.
if [ -z "${STREAM_TRAIN_SPECS:-}" ]; then
    export STREAM_TRAIN_SPECS="fiqa:train:0,nfcorpus:train:0"
    export STREAM_TRAIN_SPECS+=",scifact:train:0"
    export STREAM_TRAIN_SPECS+=",msmarco:train:5000:15000"
    export STREAM_TRAIN_SPECS+=",hotpotqa:train:5000:15000"
    export STREAM_TRAIN_SPECS+=",fever:train:5000:15000"
    export STREAM_TRAIN_SPECS+=",dbpedia-entity:dev:5000:15000"
fi
if [ -z "${STREAM_EVAL_SPECS:-}" ]; then
    export STREAM_EVAL_SPECS="fiqa:dev:0,nfcorpus:dev:0"
    export STREAM_EVAL_SPECS+=",quora:dev:1500:5000"
    export STREAM_EVAL_SPECS+=",msmarco:dev:1000:5000"
    export STREAM_EVAL_SPECS+=",hotpotqa:dev:1000:5000"
    export STREAM_EVAL_SPECS+=",fever:dev:1000:5000"
fi

export QUERY_SELECTION_MODE="${QUERY_SELECTION_MODE:-random}"
export QUERY_POOL_SIZE="${QUERY_POOL_SIZE:-0}"

export STEPS="${STEPS:-12000}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export LR="${LR:-2.0e-5}"
export ST_AFTER="${ST_AFTER:-100000}"
export CANDIDATE_K="${CANDIDATE_K:-192}"
export DENSE_TOP_K="${DENSE_TOP_K:-500}"
export BM25_TOP_K="${BM25_TOP_K:-500}"
export SAE_TOP_K="${SAE_TOP_K:-500}"
export SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
export DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-1024}"
export QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-32}"
export SAE_DOC_ACTIVE_K="${SAE_DOC_ACTIVE_K:-96}"
export SAE_QUERY_ACTIVE_K="${SAE_QUERY_ACTIVE_K:-96}"
export FEATURE_K="${FEATURE_K:-96}"
export RETRIEVAL_K="${RETRIEVAL_K:-100}"
export MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
export BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-0.30}"
export FUSION_BM25_MODE="${FUSION_BM25_MODE:-residual}"

export INITIAL_SAE_SCALE="${INITIAL_SAE_SCALE:-1.0}"
export INITIAL_BM25_SCALE="${INITIAL_BM25_SCALE:-0.30}"
export TARGET_SAE_SCALE="${TARGET_SAE_SCALE:-1.0}"
export TARGET_BM25_SCALE="${TARGET_BM25_SCALE:-0.30}"

# M150 C6-style row target: dense/BM25+dense repair dominates, BM25 is a
# bounded complement, and self-imitation is intentionally weak.
export BUILDER_TEACHER_DENSE_WEIGHT="${BUILDER_TEACHER_DENSE_WEIGHT:-0.80}"
export BUILDER_TEACHER_FUSION_RANK_WEIGHT="${BUILDER_TEACHER_FUSION_RANK_WEIGHT:-0.75}"
export BUILDER_TEACHER_BM25_RANK_WEIGHT="${BUILDER_TEACHER_BM25_RANK_WEIGHT:-0.05}"
export BUILDER_ROW_WEIGHT_BM25_HIT="${BUILDER_ROW_WEIGHT_BM25_HIT:-0.45}"
export BUILDER_ROW_WEIGHT_DENSE_HIT="${BUILDER_ROW_WEIGHT_DENSE_HIT:-4.0}"
export BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="${BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE:-2.0}"
export BUILDER_ROW_WEIGHT_RANK_REGRESSION="${BUILDER_ROW_WEIGHT_RANK_REGRESSION:-4.0}"
export BUILDER_ROW_WEIGHT_SCORE_LOW="${BUILDER_ROW_WEIGHT_SCORE_LOW:-2.5}"
export BUILDER_ROW_WEIGHT_NOT_RETRIEVED="${BUILDER_ROW_WEIGHT_NOT_RETRIEVED:-1.5}"
export BUILDER_RANK_REGRESSION_ANCHOR_TOP_K="${BUILDER_RANK_REGRESSION_ANCHOR_TOP_K:-50}"
export BUILDER_RANK_REGRESSION_MARGIN="${BUILDER_RANK_REGRESSION_MARGIN:-12}"

export LOSS_RECALL="${LOSS_RECALL:-1.35}"
export LOSS_SINGLE_CE="${LOSS_SINGLE_CE:-0.15}"
export LOSS_MULTI_CE="${LOSS_MULTI_CE:-1.00}"
export LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.65}"
export LOSS_COMPLEMENT="${LOSS_COMPLEMENT:-0.75}"
export LOSS_FINAL_HARD_PAIRWISE="${LOSS_FINAL_HARD_PAIRWISE:-0.80}"
export LOSS_SAE_HARD_PAIRWISE="${LOSS_SAE_HARD_PAIRWISE:-0.80}"
export LOSS_ROW_WEIGHTED_ADMISSION="${LOSS_ROW_WEIGHTED_ADMISSION:-1.00}"
export LOSS_BM25_FALSE_POSITIVE="${LOSS_BM25_FALSE_POSITIVE:-0.50}"
export LOSS_SAE_LOST_PRESERVATION="${LOSS_SAE_LOST_PRESERVATION:-0.80}"
export LOSS_RECONSTRUCTION="${LOSS_RECONSTRUCTION:-0.02}"
export LOSS_K_BUDGET="${LOSS_K_BUDGET:-0.0}"
export LOSS_SCALE_REGULARIZATION="${LOSS_SCALE_REGULARIZATION:-0.03}"
export HARD_PAIRWISE_TOP_NEGATIVES="${HARD_PAIRWISE_TOP_NEGATIVES:-96}"
export SELECTION_HIT_K="${SELECTION_HIT_K:-20}"
export SELECTION_HIT_WEIGHT="${SELECTION_HIT_WEIGHT:-1.30}"
export SELECTION_MRR_WEIGHT="${SELECTION_MRR_WEIGHT:-0.80}"
export SELECTION_SCALE_DRIFT_WEIGHT="${SELECTION_SCALE_DRIFT_WEIGHT:-0.05}"

export CLEARML_PROJECT="${CLEARML_PROJECT:-ii42/M170}"
export CLEARML_TASK_NAME="${CLEARML_TASK_NAME:-$RUN_NAME}"

exec "$SCRIPT_DIR/run_m160_stageb_streaming_large_spark.sh"
