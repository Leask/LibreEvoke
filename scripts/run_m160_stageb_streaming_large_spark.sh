#!/usr/bin/env bash

set -euo pipefail

# M160 Stage-B streaming runner with strict preflight checks and a broader
# official non-test surface. Small/medium current rows come from the validated
# B6 root; large corpora use streaming hard negatives so we do not rely on
# missing large-corpus BM25 caches or a one-process full-corpus evaluator.

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
SPARK_SSH_OPTS="${SPARK_SSH_OPTS:-}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
DATA_ROOT="${DATA_ROOT:-$REMOTE_ROOT/data}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-bm25sae-m160-stageb-b7-streaming-large-v1}"
SESSION="${SESSION:-bm25sae_m160_stageb_b7_streaming_large_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
STAGE_A_RUN="${STAGE_A_RUN:-bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1}"
STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_latest.pt}"

BASE_TRAIN_ROOTS="${BASE_TRAIN_ROOTS:-$RUNS_ROOT/bm25sae-m160-stageb-reset-b6-currentdeep-v1-candidate-rows}"
BASE_EVAL_ROOTS="${BASE_EVAL_ROOTS:-$RUNS_ROOT/bm25sae-m160-stageb-reset-b6-currentdeep-v1-eval-candidate-rows}"
if [ "$BASE_TRAIN_ROOTS" = "none" ]; then
    BASE_TRAIN_ROOTS=""
fi
if [ "$BASE_EVAL_ROOTS" = "none" ]; then
    BASE_EVAL_ROOTS=""
fi
SURFACE_ROOT="${SURFACE_ROOT:-$RUNS_ROOT/$RUN_NAME-surfaces}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
PREFLIGHT_ROOT="${PREFLIGHT_ROOT:-$RUNS_ROOT/$RUN_NAME-preflight}"

CONTINUITY_EVAL_CORPUS="${CONTINUITY_EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
if [ -z "${CONTINUITY_EVAL_BASELINE:-}" ]; then
    CONTINUITY_EVAL_BASELINE="$RUNS_ROOT/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-dense-baseline"
fi
CONTINUITY_BM25_CACHE="${CONTINUITY_BM25_CACHE:-$CONTINUITY_EVAL_CORPUS/bm25_index_cache.pkl}"
FULL_EVAL_DIR="${FULL_EVAL_DIR:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval}"
REUSE_EXISTING_ROWS="${REUSE_EXISTING_ROWS:-0}"
RUN_CONTINUITY_EVAL="${RUN_CONTINUITY_EVAL:-1}"

# Format: dataset:qrel_split:max_queries[:query_pool_size].
# Training specs must not use test.
# Documents remain full-corpus; max_queries samples the supervised qrel rows.
if [ -z "${STREAM_TRAIN_SPECS:-}" ]; then
    STREAM_TRAIN_SPECS="msmarco:train:1000,hotpotqa:train:1000"
    STREAM_TRAIN_SPECS+=",fever:train:1000,dbpedia-entity:dev:1000"
fi
STREAM_EVAL_SPECS="${STREAM_EVAL_SPECS:-msmarco:dev:300,hotpotqa:dev:300,fever:dev:300}"
# M160 continuation must keep BM25 visible in the row surface. The older
# dense-only stream leaves bm25_scores at zero, which is useful as a control
# but invalid for the current BM25-admission training target.
STREAM_ROW_BUILDER="${STREAM_ROW_BUILDER:-scripts/research_sae_build_streaming_bm25_dense_sae_qrels_rows.py}"
REQUIRE_BM25_SCORES="${REQUIRE_BM25_SCORES:-1}"
REQUIRE_SAE_SOURCE="${REQUIRE_SAE_SOURCE:-1}"
STREAM_BUILDER_DEVICE="${STREAM_BUILDER_DEVICE:-cuda}"
QUERY_SELECTION_MODE="${QUERY_SELECTION_MODE:-sorted}"
QUERY_POOL_SIZE="${QUERY_POOL_SIZE:-0}"
SAE_TOP_K="${SAE_TOP_K:-500}"
SAE_DOC_ACTIVE_K="${SAE_DOC_ACTIVE_K:-64}"
SAE_QUERY_ACTIVE_K="${SAE_QUERY_ACTIVE_K:-80}"

STEPS="${STEPS:-5500}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LR="${LR:-2.5e-5}"
ST_AFTER="${ST_AFTER:-100000}"
CANDIDATE_K="${CANDIDATE_K:-192}"
DENSE_TOP_K="${DENSE_TOP_K:-500}"
BM25_TOP_K="${BM25_TOP_K:-500}"
SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-96}"
FEATURE_K="${FEATURE_K:-96}"
RETRIEVAL_K="${RETRIEVAL_K:-100}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-0.30}"
FUSION_BM25_MODE="${FUSION_BM25_MODE:-residual}"
INITIAL_SAE_SCALE="${INITIAL_SAE_SCALE:-1.0}"
INITIAL_BM25_SCALE="${INITIAL_BM25_SCALE:-0.30}"
TARGET_SAE_SCALE="${TARGET_SAE_SCALE:-1.0}"
TARGET_BM25_SCALE="${TARGET_BM25_SCALE:-0.30}"
LOSS_RECALL="${LOSS_RECALL:-1.35}"
LOSS_SINGLE_CE="${LOSS_SINGLE_CE:-0.15}"
LOSS_MULTI_CE="${LOSS_MULTI_CE:-1.05}"
LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.25}"
LOSS_COMPLEMENT="${LOSS_COMPLEMENT:-0.85}"
LOSS_FINAL_HARD_PAIRWISE="${LOSS_FINAL_HARD_PAIRWISE:-0.85}"
LOSS_SAE_HARD_PAIRWISE="${LOSS_SAE_HARD_PAIRWISE:-0.85}"
LOSS_ROW_WEIGHTED_ADMISSION="${LOSS_ROW_WEIGHTED_ADMISSION:-1.0}"
LOSS_BM25_FALSE_POSITIVE="${LOSS_BM25_FALSE_POSITIVE:-0.5}"
LOSS_SAE_LOST_PRESERVATION="${LOSS_SAE_LOST_PRESERVATION:-0.8}"
LOSS_COVERAGE_BOUNDARY="${LOSS_COVERAGE_BOUNDARY:-0.0}"
COVERAGE_BOUNDARY_K="${COVERAGE_BOUNDARY_K:-20}"
COVERAGE_BOUNDARY_MARGIN="${COVERAGE_BOUNDARY_MARGIN:-0.03}"
ADMISSION_ROW_CATEGORIES="${ADMISSION_ROW_CATEGORIES:-}"
COVERAGE_ROW_CATEGORIES="${COVERAGE_ROW_CATEGORIES:-}"
SOFT_TOPK_ROW_CATEGORIES="${SOFT_TOPK_ROW_CATEGORIES:-}"
SOURCE_RANKING_ROW_CATEGORIES="${SOURCE_RANKING_ROW_CATEGORIES:-}"
HEAD_SCORE_ROW_CATEGORIES="${HEAD_SCORE_ROW_CATEGORIES:-}"
BACKGROUND_ROW_CATEGORIES="${BACKGROUND_ROW_CATEGORIES:-}"
SAE_LOST_ROW_CATEGORIES="${SAE_LOST_ROW_CATEGORIES:-}"
LOSS_SOFT_TOPK_UTILITY="${LOSS_SOFT_TOPK_UTILITY:-0.0}"
SOFT_TOPK_UTILITY_K="${SOFT_TOPK_UTILITY_K:-20}"
SOFT_TOPK_RANK_TEMPERATURE="${SOFT_TOPK_RANK_TEMPERATURE:-0.08}"
SOFT_TOPK_CUTOFF_TEMPERATURE="${SOFT_TOPK_CUTOFF_TEMPERATURE:-2.0}"
SOFT_TOPK_NDCG_WEIGHT="${SOFT_TOPK_NDCG_WEIGHT:-0.7}"
SOFT_TOPK_RECALL_WEIGHT="${SOFT_TOPK_RECALL_WEIGHT:-0.3}"
LOSS_SOURCE_RANKING_PAIRWISE="${LOSS_SOURCE_RANKING_PAIRWISE:-0.0}"
RANKING_NEGATIVE_SOURCE="${RANKING_NEGATIVE_SOURCE:-source_union}"
RANKING_NEGATIVE_TOP_K="${RANKING_NEGATIVE_TOP_K:-100}"
RANKING_NEGATIVE_MARGIN="${RANKING_NEGATIVE_MARGIN:-0.03}"
LOSS_HEAD_SCORE_DISTILL="${LOSS_HEAD_SCORE_DISTILL:-0.0}"
HEAD_SCORE_SOURCE="${HEAD_SCORE_SOURCE:-dense}"
HEAD_SCORE_TOP_K="${HEAD_SCORE_TOP_K:-20}"
HEAD_SCORE_TEMPERATURE="${HEAD_SCORE_TEMPERATURE:-1.0}"
LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN="${LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN:-0.0}"
BACKGROUND_NEGATIVE_SOURCE="${BACKGROUND_NEGATIVE_SOURCE:-bm25_or_sae}"
BACKGROUND_FALSE_POSITIVE_TOP_K="${BACKGROUND_FALSE_POSITIVE_TOP_K:-100}"
BACKGROUND_FALSE_POSITIVE_MARGIN="${BACKGROUND_FALSE_POSITIVE_MARGIN:-0.05}"
LOSS_RECONSTRUCTION="${LOSS_RECONSTRUCTION:-0.02}"
LOSS_K_BUDGET="${LOSS_K_BUDGET:-0.0}"
LOSS_SCALE_REGULARIZATION="${LOSS_SCALE_REGULARIZATION:-0.03}"
HARD_PAIRWISE_TOP_NEGATIVES="${HARD_PAIRWISE_TOP_NEGATIVES:-64}"
SELECTION_HIT_K="${SELECTION_HIT_K:-20}"
SELECTION_HIT_WEIGHT="${SELECTION_HIT_WEIGHT:-1.1}"
SELECTION_MRR_WEIGHT="${SELECTION_MRR_WEIGHT:-1.2}"
SELECTION_SCALE_DRIFT_WEIGHT="${SELECTION_SCALE_DRIFT_WEIGHT:-0.03}"
SEPARATE_QUERY_DOC_SAE="${SEPARATE_QUERY_DOC_SAE:-0}"
FREEZE_DOC_SAE="${FREEZE_DOC_SAE:-0}"
FREEZE_RETRIEVER="${FREEZE_RETRIEVER:-0}"
CLEARML_PROJECT="${CLEARML_PROJECT:-ii42_sae/M160}"
CLEARML_TASK_NAME="${CLEARML_TASK_NAME:-$RUN_NAME}"
BUILDER_TEACHER_DENSE_WEIGHT="${BUILDER_TEACHER_DENSE_WEIGHT:-1.0}"
BUILDER_TEACHER_FUSION_RANK_WEIGHT="${BUILDER_TEACHER_FUSION_RANK_WEIGHT:-0.35}"
BUILDER_TEACHER_BM25_RANK_WEIGHT="${BUILDER_TEACHER_BM25_RANK_WEIGHT:-0.0}"
BUILDER_ROW_WEIGHT_BM25_HIT="${BUILDER_ROW_WEIGHT_BM25_HIT:-1.25}"
BUILDER_ROW_WEIGHT_DENSE_HIT="${BUILDER_ROW_WEIGHT_DENSE_HIT:-3.0}"
BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="${BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE:-5.0}"
BUILDER_ROW_WEIGHT_RANK_REGRESSION="${BUILDER_ROW_WEIGHT_RANK_REGRESSION:-4.0}"
BUILDER_ROW_WEIGHT_SCORE_LOW="${BUILDER_ROW_WEIGHT_SCORE_LOW:-2.5}"
BUILDER_ROW_WEIGHT_NOT_RETRIEVED="${BUILDER_ROW_WEIGHT_NOT_RETRIEVED:-3.0}"
BUILDER_RANK_REGRESSION_ANCHOR_TOP_K="${BUILDER_RANK_REGRESSION_ANCHOR_TOP_K:-50}"
BUILDER_RANK_REGRESSION_MARGIN="${BUILDER_RANK_REGRESSION_MARGIN:-12}"

SPARK_SSH_ARGS=()
if [ -n "$SPARK_SSH_OPTS" ]; then
    # Keep training host selection canonical while allowing temporary
    # Tailscale routing workarounds, e.g. through spark-2.
    read -r -a SPARK_SSH_ARGS <<<"$SPARK_SSH_OPTS"
fi

ssh "${SPARK_SSH_ARGS[@]}" "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    DIFFSAE_DIR="$DIFFSAE_DIR" \
    RUNS_ROOT="$RUNS_ROOT" \
    DATA_ROOT="$DATA_ROOT" \
    LOG_ROOT="$LOG_ROOT" \
    CLEARML_ENV="$CLEARML_ENV" \
    CONTAINER_HOME="$CONTAINER_HOME" \
    IMAGE="$IMAGE" \
    RUN_NAME="$RUN_NAME" \
    SESSION="$SESSION" \
    CONTAINER="$CONTAINER" \
    LOG="$LOG" \
    BEIR_ROOT="$BEIR_ROOT" \
    MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \
    STAGE_A_CKPT="$STAGE_A_CKPT" \
    BASE_TRAIN_ROOTS="$BASE_TRAIN_ROOTS" \
    BASE_EVAL_ROOTS="$BASE_EVAL_ROOTS" \
    SURFACE_ROOT="$SURFACE_ROOT" \
    TRAIN_ROWS="$TRAIN_ROWS" \
    EVAL_ROWS="$EVAL_ROWS" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    PREFLIGHT_ROOT="$PREFLIGHT_ROOT" \
    CONTINUITY_EVAL_CORPUS="$CONTINUITY_EVAL_CORPUS" \
    CONTINUITY_EVAL_BASELINE="$CONTINUITY_EVAL_BASELINE" \
    CONTINUITY_BM25_CACHE="$CONTINUITY_BM25_CACHE" \
    FULL_EVAL_DIR="$FULL_EVAL_DIR" \
    REUSE_EXISTING_ROWS="$REUSE_EXISTING_ROWS" \
    RUN_CONTINUITY_EVAL="$RUN_CONTINUITY_EVAL" \
    STREAM_TRAIN_SPECS="$STREAM_TRAIN_SPECS" \
    STREAM_EVAL_SPECS="$STREAM_EVAL_SPECS" \
    STREAM_ROW_BUILDER="$STREAM_ROW_BUILDER" \
    REQUIRE_BM25_SCORES="$REQUIRE_BM25_SCORES" \
    REQUIRE_SAE_SOURCE="$REQUIRE_SAE_SOURCE" \
    STREAM_BUILDER_DEVICE="$STREAM_BUILDER_DEVICE" \
    QUERY_SELECTION_MODE="$QUERY_SELECTION_MODE" \
    QUERY_POOL_SIZE="$QUERY_POOL_SIZE" \
    SAE_TOP_K="$SAE_TOP_K" \
    SAE_DOC_ACTIVE_K="$SAE_DOC_ACTIVE_K" \
    SAE_QUERY_ACTIVE_K="$SAE_QUERY_ACTIVE_K" \
    STEPS="$STEPS" \
    BATCH_SIZE="$BATCH_SIZE" \
    LR="$LR" \
    ST_AFTER="$ST_AFTER" \
    CANDIDATE_K="$CANDIDATE_K" \
    DENSE_TOP_K="$DENSE_TOP_K" \
    BM25_TOP_K="$BM25_TOP_K" \
    SOURCE_TOP_K="$SOURCE_TOP_K" \
    DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
    QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    FEATURE_K="$FEATURE_K" \
    RETRIEVAL_K="$RETRIEVAL_K" \
    MAX_DF_RATIO="$MAX_DF_RATIO" \
    BM25_MAX_DF_RATIO="$BM25_MAX_DF_RATIO" \
    FUSION_BM25_MODE="$FUSION_BM25_MODE" \
    INITIAL_SAE_SCALE="$INITIAL_SAE_SCALE" \
    INITIAL_BM25_SCALE="$INITIAL_BM25_SCALE" \
    TARGET_SAE_SCALE="$TARGET_SAE_SCALE" \
    TARGET_BM25_SCALE="$TARGET_BM25_SCALE" \
    LOSS_RECALL="$LOSS_RECALL" \
    LOSS_SINGLE_CE="$LOSS_SINGLE_CE" \
    LOSS_MULTI_CE="$LOSS_MULTI_CE" \
    LOSS_TEACHER_KL="$LOSS_TEACHER_KL" \
    LOSS_COMPLEMENT="$LOSS_COMPLEMENT" \
    LOSS_FINAL_HARD_PAIRWISE="$LOSS_FINAL_HARD_PAIRWISE" \
    LOSS_SAE_HARD_PAIRWISE="$LOSS_SAE_HARD_PAIRWISE" \
    LOSS_ROW_WEIGHTED_ADMISSION="$LOSS_ROW_WEIGHTED_ADMISSION" \
    LOSS_BM25_FALSE_POSITIVE="$LOSS_BM25_FALSE_POSITIVE" \
    LOSS_SAE_LOST_PRESERVATION="$LOSS_SAE_LOST_PRESERVATION" \
    LOSS_COVERAGE_BOUNDARY="$LOSS_COVERAGE_BOUNDARY" \
    COVERAGE_BOUNDARY_K="$COVERAGE_BOUNDARY_K" \
    COVERAGE_BOUNDARY_MARGIN="$COVERAGE_BOUNDARY_MARGIN" \
    ADMISSION_ROW_CATEGORIES="$ADMISSION_ROW_CATEGORIES" \
    COVERAGE_ROW_CATEGORIES="$COVERAGE_ROW_CATEGORIES" \
    SOFT_TOPK_ROW_CATEGORIES="$SOFT_TOPK_ROW_CATEGORIES" \
    SOURCE_RANKING_ROW_CATEGORIES="$SOURCE_RANKING_ROW_CATEGORIES" \
    HEAD_SCORE_ROW_CATEGORIES="$HEAD_SCORE_ROW_CATEGORIES" \
    BACKGROUND_ROW_CATEGORIES="$BACKGROUND_ROW_CATEGORIES" \
    SAE_LOST_ROW_CATEGORIES="$SAE_LOST_ROW_CATEGORIES" \
    LOSS_SOFT_TOPK_UTILITY="$LOSS_SOFT_TOPK_UTILITY" \
    SOFT_TOPK_UTILITY_K="$SOFT_TOPK_UTILITY_K" \
    SOFT_TOPK_RANK_TEMPERATURE="$SOFT_TOPK_RANK_TEMPERATURE" \
    SOFT_TOPK_CUTOFF_TEMPERATURE="$SOFT_TOPK_CUTOFF_TEMPERATURE" \
    SOFT_TOPK_NDCG_WEIGHT="$SOFT_TOPK_NDCG_WEIGHT" \
    SOFT_TOPK_RECALL_WEIGHT="$SOFT_TOPK_RECALL_WEIGHT" \
    LOSS_SOURCE_RANKING_PAIRWISE="$LOSS_SOURCE_RANKING_PAIRWISE" \
    RANKING_NEGATIVE_SOURCE="$RANKING_NEGATIVE_SOURCE" \
    RANKING_NEGATIVE_TOP_K="$RANKING_NEGATIVE_TOP_K" \
    RANKING_NEGATIVE_MARGIN="$RANKING_NEGATIVE_MARGIN" \
    LOSS_HEAD_SCORE_DISTILL="$LOSS_HEAD_SCORE_DISTILL" \
    HEAD_SCORE_SOURCE="$HEAD_SCORE_SOURCE" \
    HEAD_SCORE_TOP_K="$HEAD_SCORE_TOP_K" \
    HEAD_SCORE_TEMPERATURE="$HEAD_SCORE_TEMPERATURE" \
    LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN="$LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN" \
    BACKGROUND_NEGATIVE_SOURCE="$BACKGROUND_NEGATIVE_SOURCE" \
    BACKGROUND_FALSE_POSITIVE_TOP_K="$BACKGROUND_FALSE_POSITIVE_TOP_K" \
    BACKGROUND_FALSE_POSITIVE_MARGIN="$BACKGROUND_FALSE_POSITIVE_MARGIN" \
    LOSS_RECONSTRUCTION="$LOSS_RECONSTRUCTION" \
    LOSS_K_BUDGET="$LOSS_K_BUDGET" \
    LOSS_SCALE_REGULARIZATION="$LOSS_SCALE_REGULARIZATION" \
    HARD_PAIRWISE_TOP_NEGATIVES="$HARD_PAIRWISE_TOP_NEGATIVES" \
    SELECTION_HIT_K="$SELECTION_HIT_K" \
    SELECTION_HIT_WEIGHT="$SELECTION_HIT_WEIGHT" \
    SELECTION_MRR_WEIGHT="$SELECTION_MRR_WEIGHT" \
    SELECTION_SCALE_DRIFT_WEIGHT="$SELECTION_SCALE_DRIFT_WEIGHT" \
    SEPARATE_QUERY_DOC_SAE="$SEPARATE_QUERY_DOC_SAE" \
    FREEZE_DOC_SAE="$FREEZE_DOC_SAE" \
    FREEZE_RETRIEVER="$FREEZE_RETRIEVER" \
    CLEARML_PROJECT="$CLEARML_PROJECT" \
    CLEARML_TASK_NAME="$CLEARML_TASK_NAME" \
    BUILDER_TEACHER_DENSE_WEIGHT="$BUILDER_TEACHER_DENSE_WEIGHT" \
    BUILDER_TEACHER_FUSION_RANK_WEIGHT="$BUILDER_TEACHER_FUSION_RANK_WEIGHT" \
    BUILDER_TEACHER_BM25_RANK_WEIGHT="$BUILDER_TEACHER_BM25_RANK_WEIGHT" \
    BUILDER_ROW_WEIGHT_BM25_HIT="$BUILDER_ROW_WEIGHT_BM25_HIT" \
    BUILDER_ROW_WEIGHT_DENSE_HIT="$BUILDER_ROW_WEIGHT_DENSE_HIT" \
    BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE" \
    BUILDER_ROW_WEIGHT_RANK_REGRESSION="$BUILDER_ROW_WEIGHT_RANK_REGRESSION" \
    BUILDER_ROW_WEIGHT_SCORE_LOW="$BUILDER_ROW_WEIGHT_SCORE_LOW" \
    BUILDER_ROW_WEIGHT_NOT_RETRIEVED="$BUILDER_ROW_WEIGHT_NOT_RETRIEVED" \
    BUILDER_RANK_REGRESSION_ANCHOR_TOP_K="$BUILDER_RANK_REGRESSION_ANCHOR_TOP_K" \
    BUILDER_RANK_REGRESSION_MARGIN="$BUILDER_RANK_REGRESSION_MARGIN" \
    bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME"
for file in "$STAGE_A_CKPT" "$CLEARML_ENV"; do
    if [ ! -f "$file" ]; then
        echo "missing required file: $file" >&2
        exit 1
    fi
done

tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
for path in "$TRAIN_ROWS" "$EVAL_ROWS" "$OUTPUT_DIR" "$FULL_EVAL_DIR"; do
    if [ "$REUSE_EXISTING_ROWS" = "1" ] \
        && { [ "$path" = "$TRAIN_ROWS" ] || [ "$path" = "$EVAL_ROWS" ]; }; then
        continue
    fi
    if [ -d "$path" ]; then
        mv "$path" "$path.backup.$(date +%Y%m%d-%H%M%S)"
    fi
done

JOB_DIR="$RUNS_ROOT/$RUN_NAME-job"
JOB_SCRIPT="$JOB_DIR/container_job.sh"
HOST_SCRIPT="$JOB_DIR/host_job.sh"
mkdir -p "$JOB_DIR"

cat > "$JOB_SCRIPT" <<'JOB'
#!/usr/bin/env bash
set -euo pipefail

source /clearml_env.sh || true
export CLEARML_CONFIG_FILE=/container-home/clearml.conf
python3 -m pip install --quiet --user clearml
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

split_roots() {
    local roots="$1"
    local -n output_array="$2"
    if [ -z "$roots" ]; then
        return
    fi
    IFS="," read -ra items <<< "$roots"
    for root in "${items[@]}"; do
        if [ -z "$root" ]; then
            continue
        fi
        if [ ! -f "$root/candidate_rows.jsonl" ]; then
            echo "candidate root missing rows: $root" >&2
            exit 1
        fi
        output_array+=(--input-root "$root")
    done
}

preflight_base_roots=()
split_roots "$BASE_TRAIN_ROOTS" preflight_base_roots
split_roots "$BASE_EVAL_ROOTS" preflight_base_roots
mkdir -p "$PREFLIGHT_ROOT"
preflight_candidate_args=()
for ((i = 0; i < ${#preflight_base_roots[@]}; i += 2)); do
    preflight_candidate_args+=(--candidate-root "${preflight_base_roots[i + 1]}")
done
preflight_strict_args=()
if [ "$REQUIRE_BM25_SCORES" = "1" ]; then
    preflight_strict_args+=(--require-bm25-scores)
fi
if [ "$REQUIRE_SAE_SOURCE" = "1" ]; then
    preflight_strict_args+=(--require-sae-source)
fi
python3 scripts/research_sae_stageb_preflight.py \
    --checkpoint "$STAGE_A_CKPT" \
    --materialized-root "$MATERIALIZED_ROOT" \
    --beir-root "$BEIR_ROOT" \
    --expected-dim 1024 \
    --expected-features 16384 \
    --candidate-k "$CANDIDATE_K" \
    --stream-train-specs "$STREAM_TRAIN_SPECS" \
    --stream-eval-specs "$STREAM_EVAL_SPECS" \
    "${preflight_candidate_args[@]}" \
    "${preflight_strict_args[@]}" \
    --output "$PREFLIGHT_ROOT/pre_build.json"

build_stream_rows() {
    local specs="$1"
    local split_name="$2"
    local output_array_name="$3"
    local -n output_array="$output_array_name"
    if [ -z "$specs" ]; then
        return
    fi
    IFS="," read -ra items <<< "$specs"
    for item in "${items[@]}"; do
        IFS=":" read -r dataset qrel_split max_queries spec_pool <<< "$item"
        local query_pool="$QUERY_POOL_SIZE"
        if [ -n "${spec_pool:-}" ]; then
            query_pool="$spec_pool"
        fi
        local safe="${dataset}_${qrel_split}_max${max_queries}_pool${query_pool}"
        local out="$SURFACE_ROOT/$split_name/$safe"
        if [ -f "$out/candidate_rows.jsonl" ]; then
            echo "[m160-stageb] reusing $split_name stream rows: $safe"
        else
            echo "[m160-stageb] building $split_name stream rows: $safe"
            rm -rf "$out"
            local max_args=()
            if [ "${max_queries:-0}" != "0" ]; then
                max_args+=(--max-queries "$max_queries")
            fi
            builder_args=(
                "$STREAM_ROW_BUILDER"
                --beir-root "$BEIR_ROOT"
                --materialized-root "$MATERIALIZED_ROOT"
                --dataset "$dataset"
                --qrel-split "$qrel_split"
                --output-root "$out"
                "${max_args[@]}"
                --candidate-k "$CANDIDATE_K"
                --dense-top-k "$DENSE_TOP_K"
                --doc-batch-size "$DOC_BATCH_SIZE"
                --query-batch-size "$QUERY_BATCH_SIZE"
                --device "$STREAM_BUILDER_DEVICE"
                --split "$split_name"
                --source-family "$RUN_NAME:$dataset:$qrel_split"
                --query-selection-mode "$QUERY_SELECTION_MODE"
                --query-pool-size "$query_pool"
            )
            if [[ "$STREAM_ROW_BUILDER" == *bm25_dense* ]]; then
                builder_args+=(
                    --bm25-top-k "$BM25_TOP_K"
                    --source-top-k "$SOURCE_TOP_K"
                    --bm25-max-df-ratio "$BM25_MAX_DF_RATIO"
                    --teacher-dense-weight "$BUILDER_TEACHER_DENSE_WEIGHT"
                    --teacher-fusion-rank-weight
                    "$BUILDER_TEACHER_FUSION_RANK_WEIGHT"
                    --teacher-bm25-rank-weight
                    "$BUILDER_TEACHER_BM25_RANK_WEIGHT"
                    --row-weight-bm25-hit "$BUILDER_ROW_WEIGHT_BM25_HIT"
                    --row-weight-dense-hit "$BUILDER_ROW_WEIGHT_DENSE_HIT"
                    --row-weight-bm25-false-positive
                    "$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE"
                    --row-weight-rank-regression
                    "$BUILDER_ROW_WEIGHT_RANK_REGRESSION"
                    --row-weight-score-low "$BUILDER_ROW_WEIGHT_SCORE_LOW"
                    --row-weight-not-retrieved
                    "$BUILDER_ROW_WEIGHT_NOT_RETRIEVED"
                    --rank-regression-anchor-top-k
                    "$BUILDER_RANK_REGRESSION_ANCHOR_TOP_K"
                    --rank-regression-margin "$BUILDER_RANK_REGRESSION_MARGIN"
                )
            fi
            if [[ "$STREAM_ROW_BUILDER" == *bm25_dense_sae* ]]; then
                builder_args+=(
                    --sae-checkpoint "$STAGE_A_CKPT"
                    --sae-top-k "$SAE_TOP_K"
                    --sae-doc-active-k "$SAE_DOC_ACTIVE_K"
                    --sae-query-active-k "$SAE_QUERY_ACTIVE_K"
                    --expected-dim 1024
                    --expected-features 16384
                    --row-weight-sae-lost "$BUILDER_ROW_WEIGHT_DENSE_HIT"
                    --row-weight-bm25-lost "$BUILDER_ROW_WEIGHT_SCORE_LOW"
                    --row-weight-dense-gap "$BUILDER_ROW_WEIGHT_DENSE_HIT"
                )
            fi
            python3 "${builder_args[@]}"
        fi
        output_array+=(--input-root "$out")
    done
}

if [ "$REUSE_EXISTING_ROWS" = "1" ]; then
    echo "[m160-stageb] using existing train/eval rows"
else
    train_inputs=()
    eval_inputs=()
    split_roots "$BASE_TRAIN_ROOTS" train_inputs
    split_roots "$BASE_EVAL_ROOTS" eval_inputs
    build_stream_rows "$STREAM_TRAIN_SPECS" train train_inputs
    build_stream_rows "$STREAM_EVAL_SPECS" validation eval_inputs
    python3 scripts/research_sae_merge_candidate_rows.py \
        "${train_inputs[@]}" \
        --output-root "$TRAIN_ROWS" \
        --corpus-root "$SURFACE_ROOT/unused" \
        --source-prefix "$RUN_NAME:train" \
        --split train \
        --write-filtered-corpus
    python3 scripts/research_sae_merge_candidate_rows.py \
        "${eval_inputs[@]}" \
        --output-root "$EVAL_ROWS" \
        --corpus-root "$SURFACE_ROOT/unused" \
        --source-prefix "$RUN_NAME:validation" \
        --split validation \
        --write-filtered-corpus
fi

post_preflight_args=(
    scripts/research_sae_stageb_preflight.py
    --checkpoint "$STAGE_A_CKPT"
    --materialized-root "$MATERIALIZED_ROOT"
    --beir-root "$BEIR_ROOT"
    --expected-dim 1024
    --expected-features 16384
    --candidate-k "$CANDIDATE_K"
    --candidate-root "$TRAIN_ROWS"
    --candidate-root "$EVAL_ROWS"
    --output "$PREFLIGHT_ROOT/post_merge.json"
)
if [ "$REQUIRE_BM25_SCORES" = "1" ]; then
    post_preflight_args+=(--require-bm25-scores)
fi
if [ "$REQUIRE_SAE_SOURCE" = "1" ]; then
    post_preflight_args+=(--require-sae-source)
fi
python3 "${post_preflight_args[@]}"

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --train-root "$TRAIN_ROWS" \
    --eval-root "$EVAL_ROWS" \
    --output-dir "$OUTPUT_DIR" \
    --init-checkpoint "$STAGE_A_CKPT" \
    --run-name "$RUN_NAME" \
    --candidate-k "$CANDIDATE_K" \
    --n-features 16384 \
    --feature-k "$FEATURE_K" \
    --retrieval-k "$RETRIEVAL_K" \
    --steps "$STEPS" \
    --st-after "$ST_AFTER" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LR" \
    --eval-every 250 \
    --device cuda \
    --clearml-project "$CLEARML_PROJECT" \
    --clearml-task-name "$CLEARML_TASK_NAME" \
    --fusion-normalize-sae \
    --fusion-bm25-mode "$FUSION_BM25_MODE" \
    --weighted-row-sampling \
    --initial-sae-scale "$INITIAL_SAE_SCALE" \
    --initial-bm25-scale "$INITIAL_BM25_SCALE" \
    --loss-recall "$LOSS_RECALL" \
    --loss-single-ce "$LOSS_SINGLE_CE" \
    --loss-multi-ce "$LOSS_MULTI_CE" \
    --loss-teacher-kl "$LOSS_TEACHER_KL" \
    --loss-complement "$LOSS_COMPLEMENT" \
    --loss-final-hard-pairwise "$LOSS_FINAL_HARD_PAIRWISE" \
    --loss-sae-hard-pairwise "$LOSS_SAE_HARD_PAIRWISE" \
    --loss-row-weighted-admission "$LOSS_ROW_WEIGHTED_ADMISSION" \
    --loss-bm25-false-positive "$LOSS_BM25_FALSE_POSITIVE" \
    --loss-sae-lost-preservation "$LOSS_SAE_LOST_PRESERVATION" \
    --loss-coverage-boundary "$LOSS_COVERAGE_BOUNDARY" \
    --coverage-boundary-k "$COVERAGE_BOUNDARY_K" \
    --coverage-boundary-margin "$COVERAGE_BOUNDARY_MARGIN" \
    --admission-row-categories "$ADMISSION_ROW_CATEGORIES" \
    --coverage-row-categories "$COVERAGE_ROW_CATEGORIES" \
    --soft-topk-row-categories "$SOFT_TOPK_ROW_CATEGORIES" \
    --source-ranking-row-categories "$SOURCE_RANKING_ROW_CATEGORIES" \
    --head-score-row-categories "$HEAD_SCORE_ROW_CATEGORIES" \
    --background-row-categories "$BACKGROUND_ROW_CATEGORIES" \
    --sae-lost-row-categories "$SAE_LOST_ROW_CATEGORIES" \
    --loss-soft-topk-utility "$LOSS_SOFT_TOPK_UTILITY" \
    --soft-topk-utility-k "$SOFT_TOPK_UTILITY_K" \
    --soft-topk-rank-temperature "$SOFT_TOPK_RANK_TEMPERATURE" \
    --soft-topk-cutoff-temperature "$SOFT_TOPK_CUTOFF_TEMPERATURE" \
    --soft-topk-ndcg-weight "$SOFT_TOPK_NDCG_WEIGHT" \
    --soft-topk-recall-weight "$SOFT_TOPK_RECALL_WEIGHT" \
    --loss-source-ranking-pairwise "$LOSS_SOURCE_RANKING_PAIRWISE" \
    --ranking-negative-source "$RANKING_NEGATIVE_SOURCE" \
    --ranking-negative-top-k "$RANKING_NEGATIVE_TOP_K" \
    --ranking-negative-margin "$RANKING_NEGATIVE_MARGIN" \
    --loss-head-score-distill "$LOSS_HEAD_SCORE_DISTILL" \
    --head-score-source "$HEAD_SCORE_SOURCE" \
    --head-score-top-k "$HEAD_SCORE_TOP_K" \
    --head-score-temperature "$HEAD_SCORE_TEMPERATURE" \
    --loss-background-false-positive-margin \
    "$LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN" \
    --background-negative-source "$BACKGROUND_NEGATIVE_SOURCE" \
    --background-false-positive-top-k "$BACKGROUND_FALSE_POSITIVE_TOP_K" \
    --background-false-positive-margin "$BACKGROUND_FALSE_POSITIVE_MARGIN" \
    --loss-reconstruction "$LOSS_RECONSTRUCTION" \
    --loss-k-budget "$LOSS_K_BUDGET" \
    --loss-scale-regularization "$LOSS_SCALE_REGULARIZATION" \
    --target-sae-scale "$TARGET_SAE_SCALE" \
    --target-bm25-scale "$TARGET_BM25_SCALE" \
    --hard-pairwise-top-negatives "$HARD_PAIRWISE_TOP_NEGATIVES" \
    --selection-hit-k "$SELECTION_HIT_K" \
    --selection-hit-weight "$SELECTION_HIT_WEIGHT" \
    --selection-mrr-weight "$SELECTION_MRR_WEIGHT" \
    --selection-scale-drift-weight "$SELECTION_SCALE_DRIFT_WEIGHT" \
    $(if [ "$SEPARATE_QUERY_DOC_SAE" = "1" ]; then \
        printf '%s' '--separate-query-doc-sae'; fi) \
    $(if [ "$FREEZE_DOC_SAE" = "1" ]; then \
        printf '%s' '--freeze-doc-sae'; fi) \
    $(if [ "$FREEZE_RETRIEVER" = "1" ]; then \
        printf '%s' '--freeze-retriever'; fi)

read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \
        "$OUTPUT_DIR/bm25sae_stageb_best.pt"
)
if [ "$RUN_CONTINUITY_EVAL" = "1" ]; then
    if [ ! -f "$CONTINUITY_EVAL_CORPUS/quality_qrels.json" ]; then
        echo "[m160-stageb] skip continuity eval: missing qrels under $CONTINUITY_EVAL_CORPUS"
    else
        python3 scripts/research_sae_m110_full_corpus_index_eval.py \
            --corpus-root "$CONTINUITY_EVAL_CORPUS" \
            --checkpoint "$OUTPUT_DIR/bm25sae_stageb_best.pt" \
            --output-dir "$FULL_EVAL_DIR" \
            --write-rankings \
            --bm25-cache "$CONTINUITY_BM25_CACHE" \
            --bm25-rankings-cache "$CONTINUITY_EVAL_BASELINE/m110_full_corpus_rankings.jsonl" \
            --score-fusion-sae-weight "$SAE_WEIGHT" \
            --score-fusion-bm25-weight "$BM25_WEIGHT" \
            --bm25-sae-fusion-mode "$FUSION_BM25_MODE" \
            --doc-active-k "$FEATURE_K" \
            --query-active-k "$FEATURE_K" \
            --max-df-ratio "$MAX_DF_RATIO" \
            --query-batch-size 64 \
            --doc-batch-size 2048 \
            --device cuda

        python3 scripts/research_sae_m130_miss_taxonomy.py \
            --rankings "$FULL_EVAL_DIR/m110_full_corpus_rankings.jsonl" \
            --output "$FULL_EVAL_DIR/bm25sae_miss_taxonomy.json"
    fi
else
    echo "[m160-stageb] continuity eval disabled"
fi
JOB
chmod +x "$JOB_SCRIPT"

cat > "$HOST_SCRIPT" <<HOST
#!/usr/bin/env bash
set -euo pipefail

docker run --rm \\
    --name "$CONTAINER" \\
    --gpus all \\
    --ipc=host \\
    --shm-size 8g \\
    --ulimit memlock=-1 \\
    --ulimit stack=67108864 \\
    -e HOME=/container-home \\
    -e RUN_NAME="$RUN_NAME" \\
    -e BEIR_ROOT="$BEIR_ROOT" \\
    -e MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \\
    -e STAGE_A_CKPT="$STAGE_A_CKPT" \\
    -e BASE_TRAIN_ROOTS="$BASE_TRAIN_ROOTS" \\
    -e BASE_EVAL_ROOTS="$BASE_EVAL_ROOTS" \\
    -e SURFACE_ROOT="$SURFACE_ROOT" \\
    -e TRAIN_ROWS="$TRAIN_ROWS" \\
    -e EVAL_ROWS="$EVAL_ROWS" \\
    -e OUTPUT_DIR="$OUTPUT_DIR" \\
    -e PREFLIGHT_ROOT="$PREFLIGHT_ROOT" \\
    -e CONTINUITY_EVAL_CORPUS="$CONTINUITY_EVAL_CORPUS" \\
    -e CONTINUITY_EVAL_BASELINE="$CONTINUITY_EVAL_BASELINE" \\
    -e CONTINUITY_BM25_CACHE="$CONTINUITY_BM25_CACHE" \\
    -e FULL_EVAL_DIR="$FULL_EVAL_DIR" \\
    -e REUSE_EXISTING_ROWS="$REUSE_EXISTING_ROWS" \\
    -e RUN_CONTINUITY_EVAL="$RUN_CONTINUITY_EVAL" \\
    -e STREAM_TRAIN_SPECS="$STREAM_TRAIN_SPECS" \\
    -e STREAM_EVAL_SPECS="$STREAM_EVAL_SPECS" \\
    -e STREAM_ROW_BUILDER="$STREAM_ROW_BUILDER" \\
    -e REQUIRE_BM25_SCORES="$REQUIRE_BM25_SCORES" \\
    -e REQUIRE_SAE_SOURCE="$REQUIRE_SAE_SOURCE" \\
    -e STREAM_BUILDER_DEVICE="$STREAM_BUILDER_DEVICE" \\
    -e QUERY_SELECTION_MODE="$QUERY_SELECTION_MODE" \\
    -e QUERY_POOL_SIZE="$QUERY_POOL_SIZE" \\
    -e SAE_TOP_K="$SAE_TOP_K" \\
    -e SAE_DOC_ACTIVE_K="$SAE_DOC_ACTIVE_K" \\
    -e SAE_QUERY_ACTIVE_K="$SAE_QUERY_ACTIVE_K" \\
    -e STEPS="$STEPS" \\
    -e BATCH_SIZE="$BATCH_SIZE" \\
    -e LR="$LR" \\
    -e ST_AFTER="$ST_AFTER" \\
    -e CANDIDATE_K="$CANDIDATE_K" \\
    -e DENSE_TOP_K="$DENSE_TOP_K" \\
    -e BM25_TOP_K="$BM25_TOP_K" \\
    -e SOURCE_TOP_K="$SOURCE_TOP_K" \\
    -e DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \\
    -e QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \\
    -e FEATURE_K="$FEATURE_K" \\
    -e RETRIEVAL_K="$RETRIEVAL_K" \\
    -e MAX_DF_RATIO="$MAX_DF_RATIO" \\
    -e BM25_MAX_DF_RATIO="$BM25_MAX_DF_RATIO" \\
    -e FUSION_BM25_MODE="$FUSION_BM25_MODE" \\
    -e INITIAL_SAE_SCALE="$INITIAL_SAE_SCALE" \\
    -e INITIAL_BM25_SCALE="$INITIAL_BM25_SCALE" \\
    -e TARGET_SAE_SCALE="$TARGET_SAE_SCALE" \\
    -e TARGET_BM25_SCALE="$TARGET_BM25_SCALE" \\
    -e LOSS_RECALL="$LOSS_RECALL" \\
    -e LOSS_SINGLE_CE="$LOSS_SINGLE_CE" \\
    -e LOSS_MULTI_CE="$LOSS_MULTI_CE" \\
    -e LOSS_TEACHER_KL="$LOSS_TEACHER_KL" \\
    -e LOSS_COMPLEMENT="$LOSS_COMPLEMENT" \\
    -e LOSS_FINAL_HARD_PAIRWISE="$LOSS_FINAL_HARD_PAIRWISE" \\
    -e LOSS_SAE_HARD_PAIRWISE="$LOSS_SAE_HARD_PAIRWISE" \\
    -e LOSS_ROW_WEIGHTED_ADMISSION="$LOSS_ROW_WEIGHTED_ADMISSION" \\
    -e LOSS_BM25_FALSE_POSITIVE="$LOSS_BM25_FALSE_POSITIVE" \\
    -e LOSS_SAE_LOST_PRESERVATION="$LOSS_SAE_LOST_PRESERVATION" \\
    -e LOSS_COVERAGE_BOUNDARY="$LOSS_COVERAGE_BOUNDARY" \\
    -e COVERAGE_BOUNDARY_K="$COVERAGE_BOUNDARY_K" \\
    -e COVERAGE_BOUNDARY_MARGIN="$COVERAGE_BOUNDARY_MARGIN" \\
    -e ADMISSION_ROW_CATEGORIES="$ADMISSION_ROW_CATEGORIES" \\
    -e COVERAGE_ROW_CATEGORIES="$COVERAGE_ROW_CATEGORIES" \\
    -e SOFT_TOPK_ROW_CATEGORIES="$SOFT_TOPK_ROW_CATEGORIES" \\
    -e SOURCE_RANKING_ROW_CATEGORIES="$SOURCE_RANKING_ROW_CATEGORIES" \\
    -e HEAD_SCORE_ROW_CATEGORIES="$HEAD_SCORE_ROW_CATEGORIES" \\
    -e BACKGROUND_ROW_CATEGORIES="$BACKGROUND_ROW_CATEGORIES" \\
    -e SAE_LOST_ROW_CATEGORIES="$SAE_LOST_ROW_CATEGORIES" \\
    -e LOSS_SOFT_TOPK_UTILITY="$LOSS_SOFT_TOPK_UTILITY" \\
    -e SOFT_TOPK_UTILITY_K="$SOFT_TOPK_UTILITY_K" \\
    -e SOFT_TOPK_RANK_TEMPERATURE="$SOFT_TOPK_RANK_TEMPERATURE" \\
    -e SOFT_TOPK_CUTOFF_TEMPERATURE="$SOFT_TOPK_CUTOFF_TEMPERATURE" \\
    -e SOFT_TOPK_NDCG_WEIGHT="$SOFT_TOPK_NDCG_WEIGHT" \\
    -e SOFT_TOPK_RECALL_WEIGHT="$SOFT_TOPK_RECALL_WEIGHT" \\
    -e LOSS_SOURCE_RANKING_PAIRWISE="$LOSS_SOURCE_RANKING_PAIRWISE" \\
    -e RANKING_NEGATIVE_SOURCE="$RANKING_NEGATIVE_SOURCE" \\
    -e RANKING_NEGATIVE_TOP_K="$RANKING_NEGATIVE_TOP_K" \\
    -e RANKING_NEGATIVE_MARGIN="$RANKING_NEGATIVE_MARGIN" \\
    -e LOSS_HEAD_SCORE_DISTILL="$LOSS_HEAD_SCORE_DISTILL" \\
    -e HEAD_SCORE_SOURCE="$HEAD_SCORE_SOURCE" \\
    -e HEAD_SCORE_TOP_K="$HEAD_SCORE_TOP_K" \\
    -e HEAD_SCORE_TEMPERATURE="$HEAD_SCORE_TEMPERATURE" \\
    -e LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN="$LOSS_BACKGROUND_FALSE_POSITIVE_MARGIN" \\
    -e BACKGROUND_NEGATIVE_SOURCE="$BACKGROUND_NEGATIVE_SOURCE" \\
    -e BACKGROUND_FALSE_POSITIVE_TOP_K="$BACKGROUND_FALSE_POSITIVE_TOP_K" \\
    -e BACKGROUND_FALSE_POSITIVE_MARGIN="$BACKGROUND_FALSE_POSITIVE_MARGIN" \\
    -e LOSS_RECONSTRUCTION="$LOSS_RECONSTRUCTION" \\
    -e LOSS_K_BUDGET="$LOSS_K_BUDGET" \\
    -e LOSS_SCALE_REGULARIZATION="$LOSS_SCALE_REGULARIZATION" \\
    -e HARD_PAIRWISE_TOP_NEGATIVES="$HARD_PAIRWISE_TOP_NEGATIVES" \\
    -e SELECTION_HIT_K="$SELECTION_HIT_K" \\
    -e SELECTION_HIT_WEIGHT="$SELECTION_HIT_WEIGHT" \\
    -e SELECTION_MRR_WEIGHT="$SELECTION_MRR_WEIGHT" \\
    -e SELECTION_SCALE_DRIFT_WEIGHT="$SELECTION_SCALE_DRIFT_WEIGHT" \\
    -e SEPARATE_QUERY_DOC_SAE="$SEPARATE_QUERY_DOC_SAE" \\
    -e FREEZE_DOC_SAE="$FREEZE_DOC_SAE" \\
    -e FREEZE_RETRIEVER="$FREEZE_RETRIEVER" \\
    -e CLEARML_PROJECT="$CLEARML_PROJECT" \\
    -e CLEARML_TASK_NAME="$CLEARML_TASK_NAME" \\
    -e BUILDER_TEACHER_DENSE_WEIGHT="$BUILDER_TEACHER_DENSE_WEIGHT" \\
    -e BUILDER_TEACHER_FUSION_RANK_WEIGHT="$BUILDER_TEACHER_FUSION_RANK_WEIGHT" \\
    -e BUILDER_TEACHER_BM25_RANK_WEIGHT="$BUILDER_TEACHER_BM25_RANK_WEIGHT" \\
    -e BUILDER_ROW_WEIGHT_BM25_HIT="$BUILDER_ROW_WEIGHT_BM25_HIT" \\
    -e BUILDER_ROW_WEIGHT_DENSE_HIT="$BUILDER_ROW_WEIGHT_DENSE_HIT" \\
    -e BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE" \\
    -e BUILDER_ROW_WEIGHT_RANK_REGRESSION="$BUILDER_ROW_WEIGHT_RANK_REGRESSION" \\
    -e BUILDER_ROW_WEIGHT_SCORE_LOW="$BUILDER_ROW_WEIGHT_SCORE_LOW" \\
    -e BUILDER_ROW_WEIGHT_NOT_RETRIEVED="$BUILDER_ROW_WEIGHT_NOT_RETRIEVED" \\
    -e BUILDER_RANK_REGRESSION_ANCHOR_TOP_K="$BUILDER_RANK_REGRESSION_ANCHOR_TOP_K" \\
    -e BUILDER_RANK_REGRESSION_MARGIN="$BUILDER_RANK_REGRESSION_MARGIN" \\
    -v "$CONTAINER_HOME:/container-home" \\
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \\
    -v "$REPO_DIR:/workspace" \\
    -v "$DIFFSAE_DIR:/diffsae-codex" \\
    -v "$REMOTE_ROOT:$REMOTE_ROOT" \\
    -w /workspace \\
    "$IMAGE" \\
    bash "$JOB_SCRIPT"
HOST
chmod +x "$HOST_SCRIPT"

tmux new-session -d -s "$SESSION" \
    "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"
echo "started $SESSION; log=$LOG; run=$OUTPUT_DIR"
REMOTE
