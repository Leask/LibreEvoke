#!/usr/bin/env bash

set -euo pipefail

# M211 official-error-surface canary.
#
# M210 showed that changing losses on the original candidate bank does not
# reliably transfer. This run rebuilds Stage-B rows from completed official
# full-corpus ranking outputs, so the rows are shaped by real admission and
# ranking errors from the evaluator.
#
# This is diagnostic only: it uses the completed official M210 test-ranking
# surface and splits completed datasets into train/heldout groups to test
# transfer. It is not a product promotion gate.

SPARK_HOST="${SPARK_HOST:-spark-1}"
RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
OFFICIAL_ROOT="${OFFICIAL_ROOT:-$RUNS_ROOT/ii42-m210-official-beir15-streaming-gate-v1/all-test}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

export RUN_NAME="${RUN_NAME:-ii42-m211-official-error-surface-v1}"
export SESSION="${SESSION:-ii42_m211_official_error_surface_v1}"
export CONTAINER="${CONTAINER:-$SESSION}"
export LOG="${LOG:-/home/huoju/leask/logs/$SESSION.log}"
export CLEARML_PROJECT="${CLEARML_PROJECT:-ii42_sae/M211}"
export CLEARML_TASK_NAME="${CLEARML_TASK_NAME:-$RUN_NAME}"

export MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/ii42-m190-replay-actual-beir15-pplx1024}"
export STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/ii42-m190-m150a1-replay-stagea-v1/bm25sae_stagea_best.pt}"

export CANDIDATE_K="${CANDIDATE_K:-80}"
SURFACE_ROOT="${SURFACE_ROOT:-$RUNS_ROOT/$RUN_NAME-official-error-surface-k$CANDIDATE_K}"
TRAIN_DATASETS="${TRAIN_DATASETS:-fiqa,nfcorpus,scifact,trec-covid,webis-touche2020}"
EVAL_DATASETS="${EVAL_DATASETS:-arguana,scidocs}"

export REUSE_EXISTING_ROWS="${REUSE_EXISTING_ROWS:-1}"
export TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-train-rows-k$CANDIDATE_K}"
export EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-rows-k$CANDIDATE_K}"
export OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
export FULL_EVAL_DIR="${FULL_EVAL_DIR:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval}"
export RUN_CONTINUITY_EVAL="${RUN_CONTINUITY_EVAL:-0}"

export BASE_TRAIN_ROOTS="${BASE_TRAIN_ROOTS:-none}"
export BASE_EVAL_ROOTS="${BASE_EVAL_ROOTS:-none}"

export FEATURE_K="${FEATURE_K:-96}"
export RETRIEVAL_K="${RETRIEVAL_K:-100}"
export MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
export BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-0.30}"
export SAE_DOC_ACTIVE_K="${SAE_DOC_ACTIVE_K:-64}"
export SAE_QUERY_ACTIVE_K="${SAE_QUERY_ACTIVE_K:-80}"

export STEPS="${STEPS:-1500}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export LR="${LR:-2.0e-5}"
export ST_AFTER="${ST_AFTER:-1000}"
export FUSION_BM25_MODE="${FUSION_BM25_MODE:-residual}"
export INITIAL_SAE_SCALE="${INITIAL_SAE_SCALE:-1.0}"
export INITIAL_BM25_SCALE="${INITIAL_BM25_SCALE:-0.30}"
export TARGET_SAE_SCALE="${TARGET_SAE_SCALE:-1.0}"
export TARGET_BM25_SCALE="${TARGET_BM25_SCALE:-0.30}"

export LOSS_RECALL="${LOSS_RECALL:-0.90}"
export LOSS_SINGLE_CE="${LOSS_SINGLE_CE:-0.06}"
export LOSS_MULTI_CE="${LOSS_MULTI_CE:-0.40}"
export LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.06}"
export LOSS_COMPLEMENT="${LOSS_COMPLEMENT:-0.35}"
export LOSS_FINAL_HARD_PAIRWISE="${LOSS_FINAL_HARD_PAIRWISE:-0.25}"
export LOSS_SAE_HARD_PAIRWISE="${LOSS_SAE_HARD_PAIRWISE:-0.15}"
export LOSS_ROW_WEIGHTED_ADMISSION="${LOSS_ROW_WEIGHTED_ADMISSION:-0.70}"
export LOSS_BM25_FALSE_POSITIVE="${LOSS_BM25_FALSE_POSITIVE:-0.18}"
export LOSS_SAE_LOST_PRESERVATION="${LOSS_SAE_LOST_PRESERVATION:-0.70}"
export LOSS_RECONSTRUCTION="${LOSS_RECONSTRUCTION:-0.02}"
export LOSS_K_BUDGET="${LOSS_K_BUDGET:-0.0}"
export LOSS_SCALE_REGULARIZATION="${LOSS_SCALE_REGULARIZATION:-0.03}"
export HARD_PAIRWISE_TOP_NEGATIVES="${HARD_PAIRWISE_TOP_NEGATIVES:-48}"

export LOSS_SOFT_TOPK_UTILITY="${LOSS_SOFT_TOPK_UTILITY:-1.20}"
export SOFT_TOPK_UTILITY_K="${SOFT_TOPK_UTILITY_K:-20}"
export SOFT_TOPK_RANK_TEMPERATURE="${SOFT_TOPK_RANK_TEMPERATURE:-0.08}"
export SOFT_TOPK_CUTOFF_TEMPERATURE="${SOFT_TOPK_CUTOFF_TEMPERATURE:-2.0}"
export SOFT_TOPK_NDCG_WEIGHT="${SOFT_TOPK_NDCG_WEIGHT:-0.75}"
export SOFT_TOPK_RECALL_WEIGHT="${SOFT_TOPK_RECALL_WEIGHT:-0.25}"

export LOSS_COVERAGE_BOUNDARY="${LOSS_COVERAGE_BOUNDARY:-0.0}"
export LOSS_SOURCE_RANKING_PAIRWISE="${LOSS_SOURCE_RANKING_PAIRWISE:-0.0}"
export LOSS_HEAD_SCORE_DISTILL="${LOSS_HEAD_SCORE_DISTILL:-0.10}"
export HEAD_SCORE_SOURCE="${HEAD_SCORE_SOURCE:-dense}"
export HEAD_SCORE_TOP_K="${HEAD_SCORE_TOP_K:-20}"
export HEAD_SCORE_TEMPERATURE="${HEAD_SCORE_TEMPERATURE:-1.0}"
export LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN="${LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN:-0.18}"
export BACKGROUND_NEGATIVE_SOURCE="${BACKGROUND_NEGATIVE_SOURCE:-bm25_or_sae}"
export BACKGROUND_FALSE_POSITIVE_TOP_K="${BACKGROUND_FALSE_POSITIVE_TOP_K:-100}"
export BACKGROUND_FALSE_POSITIVE_MARGIN="${BACKGROUND_FALSE_POSITIVE_MARGIN:-0.04}"

export SELECTION_HIT_K="${SELECTION_HIT_K:-20}"
export SELECTION_HIT_WEIGHT="${SELECTION_HIT_WEIGHT:-1.3}"
export SELECTION_MRR_WEIGHT="${SELECTION_MRR_WEIGHT:-1.3}"
export SELECTION_SCALE_DRIFT_WEIGHT="${SELECTION_SCALE_DRIFT_WEIGHT:-0.03}"

ssh "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    IMAGE="$IMAGE" \
    OFFICIAL_ROOT="$OFFICIAL_ROOT" \
    SURFACE_ROOT="$SURFACE_ROOT" \
    TRAIN_DATASETS="$TRAIN_DATASETS" \
    EVAL_DATASETS="$EVAL_DATASETS" \
    TRAIN_ROWS="$TRAIN_ROWS" \
    EVAL_ROWS="$EVAL_ROWS" \
    RUN_NAME="$RUN_NAME" \
    CANDIDATE_K="$CANDIDATE_K" \
    'bash -s' <<'REMOTE'
set -euo pipefail
cd "$REPO_DIR"

docker run --rm \
    -v "$REMOTE_ROOT":"$REMOTE_ROOT" \
    "$IMAGE" \
    chown -R "$(id -u):$(id -g)" \
    "$SURFACE_ROOT" "$TRAIN_ROWS" "$EVAL_ROWS" 2>/dev/null || true

docker_py() {
    docker run --rm \
        --gpus all \
        --user "$(id -u):$(id -g)" \
        -v "$REPO_DIR":/workspace \
        -v "$REMOTE_ROOT":"$REMOTE_ROOT" \
        -v "$REMOTE_ROOT/diffsae-codex":/diffsae-codex \
        -w /workspace \
        -e PYTHONPATH=/workspace/scripts:/diffsae-codex/src \
        "$IMAGE" \
        python3 "$@"
}

build_group() {
    local datasets="$1"
    local split="$2"
    local merged_root="$3"
    local roots=()
    IFS=',' read -ra items <<< "$datasets"
    for dataset in "${items[@]}"; do
        local corpus="$OFFICIAL_ROOT/$dataset"
        local rankings="$corpus/eval/m110_full_corpus_rankings.jsonl"
        local out="$SURFACE_ROOT/$split/$dataset"
        if [ ! -f "$rankings" ]; then
            echo "missing official rankings: $rankings" >&2
            exit 1
        fi
        if [ -f "$out/candidate_rows.jsonl" ]; then
            echo "[m211] reuse $split rows for $dataset"
        else
            echo "[m211] build $split rows for $dataset"
            rm -rf "$out"
            docker_py scripts/research_sae_build_indexed_bm25_dense_sae_rows.py \
                --corpus-root "$corpus" \
                --rankings "$rankings" \
                --output-root "$out" \
                --candidate-k "$CANDIDATE_K" \
                --source-top-k 100 \
                --split "$split" \
                --source-family "$RUN_NAME:$dataset:official-error" \
                --teacher-dense-weight 0.70 \
                --teacher-fusion-rank-weight 0.80 \
                --teacher-bm25-rank-weight 0.08 \
                --teacher-sae-rank-weight 0.03 \
                --row-weight-bm25-sae-hit 1.0 \
                --row-weight-sae-lost 5.0 \
                --row-weight-bm25-lost 3.0 \
                --row-weight-dense-gap 5.0 \
                --row-weight-rank-regression 5.0 \
                --row-weight-bm25-false-positive 2.5 \
                --row-weight-not-retrieved 1.5
        fi
        roots+=(--input-root "$out")
    done
    rm -rf "$merged_root"
    docker_py scripts/research_sae_merge_candidate_rows.py \
        "${roots[@]}" \
        --output-root "$merged_root" \
        --corpus-root "$SURFACE_ROOT/unused" \
        --source-prefix "$RUN_NAME:$split" \
        --split "$split" \
        --write-filtered-corpus
    docker_py scripts/research_sae_stageb_preflight.py \
        --checkpoint "/home/huoju/leask/runs/ii42-m190-m150a1-replay-stagea-v1/bm25sae_stagea_best.pt" \
        --materialized-root "/home/huoju/leask/runs/ii42-m190-replay-actual-beir15-pplx1024" \
        --beir-root "/home/huoju/leask/.cache/beir" \
        --expected-dim 1024 \
        --expected-features 16384 \
        --candidate-k "$CANDIDATE_K" \
        --candidate-root "$merged_root" \
        --require-bm25-scores \
        --require-sae-source \
        --output "$merged_root/preflight.json"
}

build_group "$TRAIN_DATASETS" train "$TRAIN_ROWS"
build_group "$EVAL_DATASETS" validation "$EVAL_ROWS"
REMOTE

exec "$(dirname "$0")/run_m160_stageb_streaming_large_spark.sh"
