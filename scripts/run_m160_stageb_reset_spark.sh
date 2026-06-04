#!/usr/bin/env bash

set -euo pipefail

# M160-specific Stage-B reset. This runner uses generated remote job scripts
# instead of deeply nested shell quoting, because this phase is expected to run
# unattended on Spark and needs reliable logs.

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/ii42_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
DATA_ROOT="${DATA_ROOT:-$REMOTE_ROOT/data}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-bm25sae-m160-stageb-reset-b0-official-v1}"
SESSION="${SESSION:-bm25sae_m160_stageb_reset_b0_official_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
STAGE_A_RUN="${STAGE_A_RUN:-bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1}"
STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_latest.pt}"
SURFACE_ROOT="${SURFACE_ROOT:-$RUNS_ROOT/$RUN_NAME-surfaces}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"

CONTINUITY_EVAL_CORPUS="${CONTINUITY_EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
CONTINUITY_EVAL_BASELINE="${CONTINUITY_EVAL_BASELINE:-$RUNS_ROOT/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-dense-baseline}"
CONTINUITY_BM25_CACHE="${CONTINUITY_BM25_CACHE:-$CONTINUITY_EVAL_CORPUS/bm25_index_cache.pkl}"
FULL_EVAL_DIR="${FULL_EVAL_DIR:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval}"
REUSE_EXISTING_ROWS="${REUSE_EXISTING_ROWS:-0}"

TRAIN_SPECS="${TRAIN_SPECS-fiqa:train:0,nfcorpus:train:0,scifact:train:0,quora:dev:5000}"
EVAL_SPECS="${EVAL_SPECS-fiqa:dev:0,nfcorpus:dev:0}"
EXTERNAL_TRAIN_ROOTS="${EXTERNAL_TRAIN_ROOTS:-}"
EXTERNAL_EVAL_ROOTS="${EXTERNAL_EVAL_ROOTS:-}"

STEPS="${STEPS:-5000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LR="${LR:-3.0e-5}"
ST_AFTER="${ST_AFTER:-3250}"
CANDIDATE_K="${CANDIDATE_K:-192}"
SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
FEATURE_K="${FEATURE_K:-96}"
RETRIEVAL_K="${RETRIEVAL_K:-100}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
FUSION_BM25_MODE="${FUSION_BM25_MODE:-additive}"
INITIAL_SAE_SCALE="${INITIAL_SAE_SCALE:-1.0}"
INITIAL_BM25_SCALE="${INITIAL_BM25_SCALE:-0.35}"
TARGET_SAE_SCALE="${TARGET_SAE_SCALE:-1.0}"
TARGET_BM25_SCALE="${TARGET_BM25_SCALE:-0.35}"
TEACHER_DENSE_WEIGHT="${TEACHER_DENSE_WEIGHT:-0.25}"
TEACHER_FUSION_RANK_WEIGHT="${TEACHER_FUSION_RANK_WEIGHT:-0.25}"
TEACHER_BM25_RANK_WEIGHT="${TEACHER_BM25_RANK_WEIGHT:-0.10}"
TEACHER_BM25_SAE_RANK_WEIGHT="${TEACHER_BM25_SAE_RANK_WEIGHT:-0.60}"
TEACHER_SAE_RANK_WEIGHT="${TEACHER_SAE_RANK_WEIGHT:-0.30}"
ROW_WEIGHT_BM25_SAE_HIT="${ROW_WEIGHT_BM25_SAE_HIT:-0.70}"
ROW_WEIGHT_DENSE_MISS="${ROW_WEIGHT_DENSE_MISS:-4.00}"
ROW_WEIGHT_SCORE_LOW="${ROW_WEIGHT_SCORE_LOW:-3.00}"
ROW_WEIGHT_NOT_RETRIEVED="${ROW_WEIGHT_NOT_RETRIEVED:-1.50}"
LOSS_RECALL="${LOSS_RECALL:-1.4}"
LOSS_SINGLE_CE="${LOSS_SINGLE_CE:-0.15}"
LOSS_MULTI_CE="${LOSS_MULTI_CE:-1.0}"
LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.15}"
LOSS_COMPLEMENT="${LOSS_COMPLEMENT:-0.9}"
LOSS_FINAL_HARD_PAIRWISE="${LOSS_FINAL_HARD_PAIRWISE:-0.8}"
LOSS_SAE_HARD_PAIRWISE="${LOSS_SAE_HARD_PAIRWISE:-0.8}"
LOSS_RECONSTRUCTION="${LOSS_RECONSTRUCTION:-0.02}"
LOSS_K_BUDGET="${LOSS_K_BUDGET:-0.0}"
LOSS_SCALE_REGULARIZATION="${LOSS_SCALE_REGULARIZATION:-0.02}"
HARD_PAIRWISE_TOP_NEGATIVES="${HARD_PAIRWISE_TOP_NEGATIVES:-64}"
SELECTION_HIT_K="${SELECTION_HIT_K:-20}"
SELECTION_HIT_WEIGHT="${SELECTION_HIT_WEIGHT:-1.5}"
SELECTION_MRR_WEIGHT="${SELECTION_MRR_WEIGHT:-1.0}"
SELECTION_SCALE_DRIFT_WEIGHT="${SELECTION_SCALE_DRIFT_WEIGHT:-0.02}"
CLEARML_PROJECT="${CLEARML_PROJECT:-ii42_sae/M160}"
CLEARML_TASK_NAME="${CLEARML_TASK_NAME:-$RUN_NAME}"

ssh "$SPARK_HOST" \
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
    SURFACE_ROOT="$SURFACE_ROOT" \
    TRAIN_ROWS="$TRAIN_ROWS" \
    EVAL_ROWS="$EVAL_ROWS" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    CONTINUITY_EVAL_CORPUS="$CONTINUITY_EVAL_CORPUS" \
    CONTINUITY_EVAL_BASELINE="$CONTINUITY_EVAL_BASELINE" \
    CONTINUITY_BM25_CACHE="$CONTINUITY_BM25_CACHE" \
    FULL_EVAL_DIR="$FULL_EVAL_DIR" \
    REUSE_EXISTING_ROWS="$REUSE_EXISTING_ROWS" \
    TRAIN_SPECS="$TRAIN_SPECS" \
    EVAL_SPECS="$EVAL_SPECS" \
    EXTERNAL_TRAIN_ROOTS="$EXTERNAL_TRAIN_ROOTS" \
    EXTERNAL_EVAL_ROOTS="$EXTERNAL_EVAL_ROOTS" \
    STEPS="$STEPS" \
    BATCH_SIZE="$BATCH_SIZE" \
    LR="$LR" \
    ST_AFTER="$ST_AFTER" \
    CANDIDATE_K="$CANDIDATE_K" \
    SOURCE_TOP_K="$SOURCE_TOP_K" \
    FEATURE_K="$FEATURE_K" \
    RETRIEVAL_K="$RETRIEVAL_K" \
    MAX_DF_RATIO="$MAX_DF_RATIO" \
    FUSION_BM25_MODE="$FUSION_BM25_MODE" \
    INITIAL_SAE_SCALE="$INITIAL_SAE_SCALE" \
    INITIAL_BM25_SCALE="$INITIAL_BM25_SCALE" \
    TARGET_SAE_SCALE="$TARGET_SAE_SCALE" \
    TARGET_BM25_SCALE="$TARGET_BM25_SCALE" \
    TEACHER_DENSE_WEIGHT="$TEACHER_DENSE_WEIGHT" \
    TEACHER_FUSION_RANK_WEIGHT="$TEACHER_FUSION_RANK_WEIGHT" \
    TEACHER_BM25_RANK_WEIGHT="$TEACHER_BM25_RANK_WEIGHT" \
    TEACHER_BM25_SAE_RANK_WEIGHT="$TEACHER_BM25_SAE_RANK_WEIGHT" \
    TEACHER_SAE_RANK_WEIGHT="$TEACHER_SAE_RANK_WEIGHT" \
    ROW_WEIGHT_BM25_SAE_HIT="$ROW_WEIGHT_BM25_SAE_HIT" \
    ROW_WEIGHT_DENSE_MISS="$ROW_WEIGHT_DENSE_MISS" \
    ROW_WEIGHT_SCORE_LOW="$ROW_WEIGHT_SCORE_LOW" \
    ROW_WEIGHT_NOT_RETRIEVED="$ROW_WEIGHT_NOT_RETRIEVED" \
    LOSS_RECALL="$LOSS_RECALL" \
    LOSS_SINGLE_CE="$LOSS_SINGLE_CE" \
    LOSS_MULTI_CE="$LOSS_MULTI_CE" \
    LOSS_TEACHER_KL="$LOSS_TEACHER_KL" \
    LOSS_COMPLEMENT="$LOSS_COMPLEMENT" \
    LOSS_FINAL_HARD_PAIRWISE="$LOSS_FINAL_HARD_PAIRWISE" \
    LOSS_SAE_HARD_PAIRWISE="$LOSS_SAE_HARD_PAIRWISE" \
    LOSS_RECONSTRUCTION="$LOSS_RECONSTRUCTION" \
    LOSS_K_BUDGET="$LOSS_K_BUDGET" \
    LOSS_SCALE_REGULARIZATION="$LOSS_SCALE_REGULARIZATION" \
    HARD_PAIRWISE_TOP_NEGATIVES="$HARD_PAIRWISE_TOP_NEGATIVES" \
    SELECTION_HIT_K="$SELECTION_HIT_K" \
    SELECTION_HIT_WEIGHT="$SELECTION_HIT_WEIGHT" \
    SELECTION_MRR_WEIGHT="$SELECTION_MRR_WEIGHT" \
    SELECTION_SCALE_DRIFT_WEIGHT="$SELECTION_SCALE_DRIFT_WEIGHT" \
    CLEARML_PROJECT="$CLEARML_PROJECT" \
    CLEARML_TASK_NAME="$CLEARML_TASK_NAME" \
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

build_rows_for_specs() {
    local specs="$1"
    local split_name="$2"
    local merged_root="$3"
    local external_roots="$4"
    local input_args=()
    if [ -n "$specs" ]; then
        IFS="," read -ra items <<< "$specs"
        for item in "${items[@]}"; do
            IFS=":" read -r dataset qrel_splits max_queries <<< "$item"
            local safe="${dataset}_${qrel_splits//+/_}_max${max_queries}"
            local surface="$SURFACE_ROOT/$split_name/$safe"
            local ranking_dir="$surface/stagea-rankings"
            local rows_dir="$surface/candidate-rows"
            local qrel_args=()
            IFS="+" read -ra qrels <<< "$qrel_splits"
            for qrel in "${qrels[@]}"; do
                qrel_args+=(--qrel-split "$qrel")
            done
            local max_args=()
            if [ "${max_queries:-0}" != "0" ]; then
                max_args+=(--max-queries "$max_queries")
            fi

            if [ -f "$rows_dir/m130_candidate_rows_summary.json" ] \
                && [ -f "$ranking_dir/m110_full_corpus_rankings.jsonl" ]; then
                echo "[m160-reset] reusing $split_name surface: $safe"
                input_args+=(--input-root "$rows_dir")
                continue
            fi

            echo "[m160-reset] building $split_name surface: $safe"
            rm -rf "$surface"
            mkdir -p "$surface"
            python3 scripts/research_sae_prepare_beir_qrels_surface.py \
                --beir-root "$BEIR_ROOT" \
                --materialized-root "$MATERIALIZED_ROOT" \
                --dataset "$dataset" \
                --output-root "$surface" \
                "${qrel_args[@]}" \
                "${max_args[@]}"

            python3 scripts/research_sae_m110_full_corpus_index_eval.py \
                --corpus-root "$surface" \
                --checkpoint "$STAGE_A_CKPT" \
                --output-dir "$ranking_dir" \
                --top-k "$SOURCE_TOP_K" \
                --write-rankings \
                --bm25-cache "$MATERIALIZED_ROOT/$dataset/bm25_index_cache.pkl" \
                --score-fusion-sae-weight 1.0 \
                --score-fusion-bm25-weight 0.35 \
                --bm25-sae-fusion-mode "$FUSION_BM25_MODE" \
                --doc-active-k "$FEATURE_K" \
                --query-active-k "$FEATURE_K" \
                --max-df-ratio "$MAX_DF_RATIO" \
                --query-batch-size 64 \
                --doc-batch-size 2048 \
                --device cuda

            python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \
                --embedding-root "$surface" \
                --rankings "$ranking_dir/m110_full_corpus_rankings.jsonl" \
                --output-root "$rows_dir" \
                --candidate-k "$CANDIDATE_K" \
                --source-top-k "$SOURCE_TOP_K" \
                --split "$split_name" \
                --source-family "$RUN_NAME:$dataset:$qrel_splits" \
                --teacher-dense-weight "$TEACHER_DENSE_WEIGHT" \
                --teacher-fusion-rank-weight "$TEACHER_FUSION_RANK_WEIGHT" \
                --teacher-bm25-rank-weight "$TEACHER_BM25_RANK_WEIGHT" \
                --teacher-bm25-sae-rank-weight "$TEACHER_BM25_SAE_RANK_WEIGHT" \
                --teacher-sae-rank-weight "$TEACHER_SAE_RANK_WEIGHT" \
                --keep-hard-negative-order \
                --row-weight-bm25-sae-hit "$ROW_WEIGHT_BM25_SAE_HIT" \
                --row-weight-dense-miss "$ROW_WEIGHT_DENSE_MISS" \
                --row-weight-score-low "$ROW_WEIGHT_SCORE_LOW" \
                --row-weight-not-retrieved "$ROW_WEIGHT_NOT_RETRIEVED"
            input_args+=(--input-root "$rows_dir")
        done
    fi

    if [ -n "$external_roots" ]; then
        IFS="," read -ra roots <<< "$external_roots"
        for root in "${roots[@]}"; do
            if [ -z "$root" ]; then
                continue
            fi
            if [ ! -f "$root/candidate_rows.jsonl" ]; then
                echo "external candidate root missing rows: $root" >&2
                exit 1
            fi
            echo "[m160-reset] adding external $split_name root: $root"
            input_args+=(--input-root "$root")
        done
    fi

    if [ "${#input_args[@]}" -eq 0 ]; then
        echo "no candidate roots for $split_name" >&2
        exit 1
    fi

    rm -rf "$merged_root"
    python3 scripts/research_sae_merge_candidate_rows.py \
        "${input_args[@]}" \
        --output-root "$merged_root" \
        --corpus-root "$SURFACE_ROOT/unused" \
        --source-prefix "$RUN_NAME:$split_name" \
        --split "$split_name" \
        --write-filtered-corpus
}

if [ "$REUSE_EXISTING_ROWS" = "1" ]; then
    echo "[m160-reset] using existing train/eval rows"
else
    build_rows_for_specs \
        "$TRAIN_SPECS" train "$TRAIN_ROWS" "$EXTERNAL_TRAIN_ROOTS"
    build_rows_for_specs \
        "$EVAL_SPECS" validation "$EVAL_ROWS" "$EXTERNAL_EVAL_ROOTS"
fi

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
    --loss-reconstruction "$LOSS_RECONSTRUCTION" \
    --loss-k-budget "$LOSS_K_BUDGET" \
    --loss-scale-regularization "$LOSS_SCALE_REGULARIZATION" \
    --target-sae-scale "$TARGET_SAE_SCALE" \
    --target-bm25-scale "$TARGET_BM25_SCALE" \
    --hard-pairwise-top-negatives "$HARD_PAIRWISE_TOP_NEGATIVES" \
    --selection-hit-k "$SELECTION_HIT_K" \
    --selection-hit-weight "$SELECTION_HIT_WEIGHT" \
    --selection-mrr-weight "$SELECTION_MRR_WEIGHT" \
    --selection-scale-drift-weight "$SELECTION_SCALE_DRIFT_WEIGHT"

read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \
        "$OUTPUT_DIR/bm25sae_stageb_best.pt"
)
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
JOB
chmod +x "$JOB_SCRIPT"

cat > "$HOST_SCRIPT" <<HOST
#!/usr/bin/env bash
set -euo pipefail

docker run --rm \
    --name "$CONTAINER" \
    --gpus all \
    --ipc=host \
    --shm-size 8g \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -e HOME=/container-home \
    -e BEIR_ROOT="$BEIR_ROOT" \
    -e MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \
    -e STAGE_A_CKPT="$STAGE_A_CKPT" \
    -e SURFACE_ROOT="$SURFACE_ROOT" \
    -e TRAIN_ROWS="$TRAIN_ROWS" \
    -e EVAL_ROWS="$EVAL_ROWS" \
    -e OUTPUT_DIR="$OUTPUT_DIR" \
    -e CONTINUITY_EVAL_CORPUS="$CONTINUITY_EVAL_CORPUS" \
    -e CONTINUITY_EVAL_BASELINE="$CONTINUITY_EVAL_BASELINE" \
    -e CONTINUITY_BM25_CACHE="$CONTINUITY_BM25_CACHE" \
    -e FULL_EVAL_DIR="$FULL_EVAL_DIR" \
    -e REUSE_EXISTING_ROWS="$REUSE_EXISTING_ROWS" \
    -e TRAIN_SPECS="$TRAIN_SPECS" \
    -e EVAL_SPECS="$EVAL_SPECS" \
    -e EXTERNAL_TRAIN_ROOTS="$EXTERNAL_TRAIN_ROOTS" \
    -e EXTERNAL_EVAL_ROOTS="$EXTERNAL_EVAL_ROOTS" \
    -e STEPS="$STEPS" \
    -e BATCH_SIZE="$BATCH_SIZE" \
    -e LR="$LR" \
    -e ST_AFTER="$ST_AFTER" \
    -e CANDIDATE_K="$CANDIDATE_K" \
    -e SOURCE_TOP_K="$SOURCE_TOP_K" \
    -e FEATURE_K="$FEATURE_K" \
    -e RETRIEVAL_K="$RETRIEVAL_K" \
    -e MAX_DF_RATIO="$MAX_DF_RATIO" \
    -e FUSION_BM25_MODE="$FUSION_BM25_MODE" \
    -e INITIAL_SAE_SCALE="$INITIAL_SAE_SCALE" \
    -e INITIAL_BM25_SCALE="$INITIAL_BM25_SCALE" \
    -e TARGET_SAE_SCALE="$TARGET_SAE_SCALE" \
    -e TARGET_BM25_SCALE="$TARGET_BM25_SCALE" \
    -e TEACHER_DENSE_WEIGHT="$TEACHER_DENSE_WEIGHT" \
    -e TEACHER_FUSION_RANK_WEIGHT="$TEACHER_FUSION_RANK_WEIGHT" \
    -e TEACHER_BM25_RANK_WEIGHT="$TEACHER_BM25_RANK_WEIGHT" \
    -e TEACHER_BM25_SAE_RANK_WEIGHT="$TEACHER_BM25_SAE_RANK_WEIGHT" \
    -e TEACHER_SAE_RANK_WEIGHT="$TEACHER_SAE_RANK_WEIGHT" \
    -e ROW_WEIGHT_BM25_SAE_HIT="$ROW_WEIGHT_BM25_SAE_HIT" \
    -e ROW_WEIGHT_DENSE_MISS="$ROW_WEIGHT_DENSE_MISS" \
    -e ROW_WEIGHT_SCORE_LOW="$ROW_WEIGHT_SCORE_LOW" \
    -e ROW_WEIGHT_NOT_RETRIEVED="$ROW_WEIGHT_NOT_RETRIEVED" \
    -e LOSS_RECALL="$LOSS_RECALL" \
    -e LOSS_SINGLE_CE="$LOSS_SINGLE_CE" \
    -e LOSS_MULTI_CE="$LOSS_MULTI_CE" \
    -e LOSS_TEACHER_KL="$LOSS_TEACHER_KL" \
    -e LOSS_COMPLEMENT="$LOSS_COMPLEMENT" \
    -e LOSS_FINAL_HARD_PAIRWISE="$LOSS_FINAL_HARD_PAIRWISE" \
    -e LOSS_SAE_HARD_PAIRWISE="$LOSS_SAE_HARD_PAIRWISE" \
    -e LOSS_RECONSTRUCTION="$LOSS_RECONSTRUCTION" \
    -e LOSS_K_BUDGET="$LOSS_K_BUDGET" \
    -e LOSS_SCALE_REGULARIZATION="$LOSS_SCALE_REGULARIZATION" \
    -e HARD_PAIRWISE_TOP_NEGATIVES="$HARD_PAIRWISE_TOP_NEGATIVES" \
    -e SELECTION_HIT_K="$SELECTION_HIT_K" \
    -e SELECTION_HIT_WEIGHT="$SELECTION_HIT_WEIGHT" \
    -e SELECTION_MRR_WEIGHT="$SELECTION_MRR_WEIGHT" \
    -e SELECTION_SCALE_DRIFT_WEIGHT="$SELECTION_SCALE_DRIFT_WEIGHT" \
    -e RUN_NAME="$RUN_NAME" \
    -e CLEARML_PROJECT="$CLEARML_PROJECT" \
    -e CLEARML_TASK_NAME="$CLEARML_TASK_NAME" \
    -v "$CONTAINER_HOME:/container-home" \
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \
    -v "$REPO_DIR:/workspace" \
    -v "$DIFFSAE_DIR:/diffsae-codex" \
    -v "$REMOTE_ROOT:$REMOTE_ROOT" \
    -w /workspace \
    "$IMAGE" \
    bash "$JOB_SCRIPT"
HOST
chmod +x "$HOST_SCRIPT"

tmux new-session -d -s "$SESSION" \
    "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"
echo "started $SESSION; log=$LOG; run=$OUTPUT_DIR"
REMOTE
