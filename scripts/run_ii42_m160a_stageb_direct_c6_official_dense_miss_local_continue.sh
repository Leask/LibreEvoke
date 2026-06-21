#!/usr/bin/env bash

set -euo pipefail

# Local continuation for ii42 M160A C6 dense-miss training.
#
# This assumes /home/huoju/leask has been synchronized from the Spark host.
# It does not rebuild candidate rows; it continues from a copied checkpoint
# using the already materialized train/eval rows.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

BASE_RUN="${BASE_RUN:-ii42-m160a-stageb-direct-c6-official-dense-miss-v1}"
STAGE_C_RUN="${STAGE_C_RUN:-${BASE_RUN}-local-cont-v1}"
SESSION="${SESSION:-ii42_m160a_stageb_direct_c6_official_dense_miss_local_cont_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$BASE_RUN-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$BASE_RUN-eval-candidate-rows}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-$RUNS_ROOT/$BASE_RUN/bm25sae_stageb_best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$STAGE_C_RUN}"
EVAL_OUTPUT="${EVAL_OUTPUT:-$RUNS_ROOT/$STAGE_C_RUN-full-corpus-eval}"

EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
EVAL_BM25_CACHE="${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"
BM25_RANKINGS_CACHE="${BM25_RANKINGS_CACHE:-$RUNS_ROOT/bm25sae-m160a-latest-stageb-direct-v1-full-corpus-eval-doc64-q80/m110_full_corpus_rankings.jsonl}"

STAGE_C_STEPS="${STAGE_C_STEPS:-3000}"
STAGE_C_ST_AFTER="${STAGE_C_ST_AFTER:-1}"
STAGE_C_BATCH_SIZE="${STAGE_C_BATCH_SIZE:-10}"
STAGE_C_EVAL_BATCH_SIZE="${STAGE_C_EVAL_BATCH_SIZE:-64}"
STAGE_C_LR="${STAGE_C_LR:-5.0e-5}"
STAGE_C_CANDIDATE_K="${STAGE_C_CANDIDATE_K:-160}"
STAGE_C_EVAL_EVERY="${STAGE_C_EVAL_EVERY:-250}"
STAGE_C_N_FEATURES="${STAGE_C_N_FEATURES:-16384}"
STAGE_C_FEATURE_K="${STAGE_C_FEATURE_K:-96}"
STAGE_C_QUERY_FEATURE_K="${STAGE_C_QUERY_FEATURE_K:-0}"
STAGE_C_DOC_FEATURE_K="${STAGE_C_DOC_FEATURE_K:-0}"
STAGE_C_DOC_ACTIVE_K="${STAGE_C_DOC_ACTIVE_K:-96}"
STAGE_C_QUERY_ACTIVE_K="${STAGE_C_QUERY_ACTIVE_K:-96}"
STAGE_C_MAX_DF_RATIO="${STAGE_C_MAX_DF_RATIO:-0.12}"
SKIP_FULL_EVAL="${SKIP_FULL_EVAL:-0}"
REQUIRE_FULL_EVAL="${REQUIRE_FULL_EVAL:-0}"
STAGE_C_ACCEL_ARGS="${STAGE_C_ACCEL_ARGS:-}"

STAGE_C_TRAIN_EXTRA_ARGS="${STAGE_C_TRAIN_EXTRA_ARGS:-\
--fusion-normalize-sae \
--weighted-row-sampling \
--loss-recall 1.35 \
--loss-multi-ce 1.0 \
--loss-teacher-kl 0.65 \
--loss-complement 0.75 \
--loss-scale-regularization 0.01 \
--target-sae-scale 1.0 \
--target-bm25-scale 0.45 \
--selection-hit-k 20 \
--selection-hit-weight 1.3 \
--selection-mrr-weight 0.8 \
--selection-scale-drift-weight 0.05}"

STAGE_C_CLEARML_PROJECT="${STAGE_C_CLEARML_PROJECT:-ii42/M160}"
STAGE_C_CLEARML_TASK_NAME="${STAGE_C_CLEARML_TASK_NAME:-$STAGE_C_RUN}"
STAGE_C_CHECKPOINT_ID="${STAGE_C_CHECKPOINT_ID:-$STAGE_C_RUN}"
STAGE_C_LINEAGE="${STAGE_C_LINEAGE:-Stage-A + matched Stage-B continuation}"
STAGE_C_EXPERIMENT_STAGE="${STAGE_C_EXPERIMENT_STAGE:-Q1-B}"
STAGE_C_ROWS_LABEL="${STAGE_C_ROWS_LABEL:-$BASE_RUN}"

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME" "$OUTPUT_DIR" "$EVAL_OUTPUT"
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

docker run --rm \
    -i \
    --name "$CONTAINER" \
    --gpus all \
    --ipc=host \
    --shm-size 8g \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -e HOME=/container-home \
    -e TRAIN_ROWS="$TRAIN_ROWS" \
    -e EVAL_ROWS="$EVAL_ROWS" \
    -e INIT_CHECKPOINT="$INIT_CHECKPOINT" \
    -e OUTPUT_DIR="$OUTPUT_DIR" \
    -e EVAL_OUTPUT="$EVAL_OUTPUT" \
    -e STAGE_C_RUN="$STAGE_C_RUN" \
    -e EVAL_CORPUS="$EVAL_CORPUS" \
    -e EVAL_BM25_CACHE="$EVAL_BM25_CACHE" \
    -e BM25_RANKINGS_CACHE="$BM25_RANKINGS_CACHE" \
    -e STAGE_C_STEPS="$STAGE_C_STEPS" \
    -e STAGE_C_ST_AFTER="$STAGE_C_ST_AFTER" \
    -e STAGE_C_BATCH_SIZE="$STAGE_C_BATCH_SIZE" \
    -e STAGE_C_EVAL_BATCH_SIZE="$STAGE_C_EVAL_BATCH_SIZE" \
    -e STAGE_C_LR="$STAGE_C_LR" \
    -e STAGE_C_CANDIDATE_K="$STAGE_C_CANDIDATE_K" \
    -e STAGE_C_EVAL_EVERY="$STAGE_C_EVAL_EVERY" \
    -e STAGE_C_N_FEATURES="$STAGE_C_N_FEATURES" \
    -e STAGE_C_FEATURE_K="$STAGE_C_FEATURE_K" \
    -e STAGE_C_QUERY_FEATURE_K="$STAGE_C_QUERY_FEATURE_K" \
    -e STAGE_C_DOC_FEATURE_K="$STAGE_C_DOC_FEATURE_K" \
    -e STAGE_C_DOC_ACTIVE_K="$STAGE_C_DOC_ACTIVE_K" \
    -e STAGE_C_QUERY_ACTIVE_K="$STAGE_C_QUERY_ACTIVE_K" \
    -e STAGE_C_MAX_DF_RATIO="$STAGE_C_MAX_DF_RATIO" \
    -e SKIP_FULL_EVAL="$SKIP_FULL_EVAL" \
    -e REQUIRE_FULL_EVAL="$REQUIRE_FULL_EVAL" \
    -e STAGE_C_ACCEL_ARGS="$STAGE_C_ACCEL_ARGS" \
    -e STAGE_C_TRAIN_EXTRA_ARGS="$STAGE_C_TRAIN_EXTRA_ARGS" \
    -e STAGE_C_CLEARML_PROJECT="$STAGE_C_CLEARML_PROJECT" \
    -e STAGE_C_CLEARML_TASK_NAME="$STAGE_C_CLEARML_TASK_NAME" \
    -e STAGE_C_CHECKPOINT_ID="$STAGE_C_CHECKPOINT_ID" \
    -e STAGE_C_LINEAGE="$STAGE_C_LINEAGE" \
    -e STAGE_C_EXPERIMENT_STAGE="$STAGE_C_EXPERIMENT_STAGE" \
    -e STAGE_C_ROWS_LABEL="$STAGE_C_ROWS_LABEL" \
    -v "$CONTAINER_HOME":/container-home \
    -v "$REPO_DIR":/workspace \
    -v "$DIFFSAE_DIR":/diffsae-codex \
    -v "$REMOTE_ROOT":"$REMOTE_ROOT" \
    -v "$CLEARML_ENV":/clearml_env.sh:ro \
    -w /workspace \
    "$IMAGE" \
    bash -s 2>&1 <<'CONTAINER_SCRIPT' | tee "$LOG"
set -euo pipefail
source /clearml_env.sh || true
export CLEARML_CONFIG_FILE=/container-home/clearml.conf
python3 -m pip install --quiet --user clearml
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
INIT_CHECKPOINT_ARGS=()
if [[ -n "${INIT_CHECKPOINT:-}" ]]; then
    INIT_CHECKPOINT_ARGS=(--init-checkpoint "$INIT_CHECKPOINT")
fi

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --train-root "$TRAIN_ROWS" \
    --eval-root "$EVAL_ROWS" \
    --output-dir "$OUTPUT_DIR" \
    "${INIT_CHECKPOINT_ARGS[@]}" \
    --run-name "$STAGE_C_RUN" \
    --checkpoint-id "$STAGE_C_CHECKPOINT_ID" \
    --lineage "$STAGE_C_LINEAGE" \
    --experiment-stage "$STAGE_C_EXPERIMENT_STAGE" \
    --stage-b-rows-label "$STAGE_C_ROWS_LABEL" \
    --candidate-k "$STAGE_C_CANDIDATE_K" \
    --n-features "$STAGE_C_N_FEATURES" \
    --feature-k "$STAGE_C_FEATURE_K" \
    --query-feature-k "$STAGE_C_QUERY_FEATURE_K" \
    --doc-feature-k "$STAGE_C_DOC_FEATURE_K" \
    --steps "$STAGE_C_STEPS" \
    --st-after "$STAGE_C_ST_AFTER" \
    --batch-size "$STAGE_C_BATCH_SIZE" \
    --eval-batch-size "$STAGE_C_EVAL_BATCH_SIZE" \
    --lr "$STAGE_C_LR" \
    --eval-every "$STAGE_C_EVAL_EVERY" \
    --device cuda \
    --clearml-project "$STAGE_C_CLEARML_PROJECT" \
    --clearml-task-name "$STAGE_C_CLEARML_TASK_NAME" \
    $STAGE_C_ACCEL_ARGS \
    $STAGE_C_TRAIN_EXTRA_ARGS

read STAGE_C_SAE_WEIGHT STAGE_C_BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \
        "$OUTPUT_DIR/bm25sae_stageb_best.pt"
)

if [[ "$SKIP_FULL_EVAL" == "1" ]]; then
    echo "SKIP_FULL_EVAL=1; training checkpoint written to $OUTPUT_DIR"
    exit 0
fi

missing_eval_files=()
for required_path in \
    "$EVAL_CORPUS/quality_qrels.json" \
    "$EVAL_CORPUS/documents.jsonl" \
    "$EVAL_CORPUS/queries.jsonl"
do
    if [[ ! -f "$required_path" ]]; then
        missing_eval_files+=("$required_path")
    fi
done
if (( ${#missing_eval_files[@]} > 0 )); then
    echo "Full-corpus eval input is incomplete; training checkpoint written to $OUTPUT_DIR"
    printf 'missing eval input: %s\n' "${missing_eval_files[@]}"
    if [[ "$REQUIRE_FULL_EVAL" == "1" ]]; then
        exit 1
    fi
    echo "Set REQUIRE_FULL_EVAL=1 to fail on missing eval inputs, or pass a valid EVAL_CORPUS."
    exit 0
fi

BM25_RANKINGS_CACHE_ARGS=()
if [[ -n "${BM25_RANKINGS_CACHE:-}" ]]; then
    if [[ -f "$BM25_RANKINGS_CACHE" ]]; then
        BM25_RANKINGS_CACHE_ARGS=(--bm25-rankings-cache "$BM25_RANKINGS_CACHE")
    else
        echo "BM25 rankings cache not found; recomputing BM25 rankings: $BM25_RANKINGS_CACHE"
    fi
fi

python3 scripts/research_sae_m110_full_corpus_index_eval.py \
    --corpus-root "$EVAL_CORPUS" \
    --checkpoint "$OUTPUT_DIR/bm25sae_stageb_best.pt" \
    --output-dir "$EVAL_OUTPUT" \
    --write-rankings \
    --bm25-cache "$EVAL_BM25_CACHE" \
    "${BM25_RANKINGS_CACHE_ARGS[@]}" \
    --score-fusion-sae-weight "$STAGE_C_SAE_WEIGHT" \
    --score-fusion-bm25-weight "$STAGE_C_BM25_WEIGHT" \
    --doc-active-k "$STAGE_C_DOC_ACTIVE_K" \
    --query-active-k "$STAGE_C_QUERY_ACTIVE_K" \
    --max-df-ratio "$STAGE_C_MAX_DF_RATIO" \
    --query-batch-size 64 \
    --doc-batch-size 2048 \
    --device cuda

python3 scripts/research_sae_m130_miss_taxonomy.py \
    --rankings "$EVAL_OUTPUT/m110_full_corpus_rankings.jsonl" \
    --output "$EVAL_OUTPUT/bm25sae_miss_taxonomy.json"
CONTAINER_SCRIPT
