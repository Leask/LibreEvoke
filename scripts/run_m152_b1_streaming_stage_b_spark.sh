#!/usr/bin/env bash

set -euo pipefail

# M152 B1 adds streaming full-corpus dense hard negatives from larger BEIR
# corpora, then merges them with the B0 qrels surface. This is the first step
# away from narrow candidate-surface overfitting.

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
DATA_ROOT="${DATA_ROOT:-$REMOTE_ROOT/data}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-bm25sae-m152-b1-streaming-stageb-v1}"
SESSION="${SESSION:-bm25sae_m152_b1_streaming_stageb_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/bm25sae-m150-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt}"
B0_TRAIN_ROWS="${B0_TRAIN_ROWS:-$RUNS_ROOT/bm25sae-m152-broad-supervised-stageb-b0-lite-v1-candidate-rows.backup.20260601-111024}"
B0_EVAL_ROWS="${B0_EVAL_ROWS:-$RUNS_ROOT/bm25sae-m152-broad-supervised-stageb-b0-lite-v1-eval-candidate-rows.backup.20260601-111024}"
SURFACE_ROOT="${SURFACE_ROOT:-$RUNS_ROOT/$RUN_NAME-surfaces}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"

CONTINUITY_EVAL_CORPUS="${CONTINUITY_EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
CONTINUITY_EVAL_BASELINE="${CONTINUITY_EVAL_BASELINE:-$RUNS_ROOT/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-dense-baseline}"
CONTINUITY_BM25_CACHE="${CONTINUITY_BM25_CACHE:-$CONTINUITY_EVAL_CORPUS/bm25_index_cache.pkl}"
FULL_EVAL_DIR="${FULL_EVAL_DIR:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval}"

# Format: dataset:qrel_split:max_queries. Keep slices small until the large
# corpus streaming path is proven. Documents are always full-corpus.
STREAM_TRAIN_SPECS="${STREAM_TRAIN_SPECS:-dbpedia-entity:dev:67,fever:train:100,hotpotqa:train:100,msmarco:train:100}"
STREAM_EVAL_SPECS="${STREAM_EVAL_SPECS:-fiqa:dev:0,nfcorpus:dev:0}"

STEPS="${STEPS:-4500}"
BATCH_SIZE="${BATCH_SIZE:-6}"
LR="${LR:-2.0e-5}"
ST_AFTER="${ST_AFTER:-3000}"
CANDIDATE_K="${CANDIDATE_K:-192}"
DENSE_TOP_K="${DENSE_TOP_K:-500}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-96}"
FEATURE_K="${FEATURE_K:-128}"
RETRIEVAL_K="${RETRIEVAL_K:-100}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"

ssh "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    DIFFSAE_DIR="$DIFFSAE_DIR" \
    RUNS_ROOT="$RUNS_ROOT" \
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
    B0_TRAIN_ROWS="$B0_TRAIN_ROWS" \
    B0_EVAL_ROWS="$B0_EVAL_ROWS" \
    SURFACE_ROOT="$SURFACE_ROOT" \
    TRAIN_ROWS="$TRAIN_ROWS" \
    EVAL_ROWS="$EVAL_ROWS" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    CONTINUITY_EVAL_CORPUS="$CONTINUITY_EVAL_CORPUS" \
    CONTINUITY_EVAL_BASELINE="$CONTINUITY_EVAL_BASELINE" \
    CONTINUITY_BM25_CACHE="$CONTINUITY_BM25_CACHE" \
    FULL_EVAL_DIR="$FULL_EVAL_DIR" \
    STREAM_TRAIN_SPECS="$STREAM_TRAIN_SPECS" \
    STREAM_EVAL_SPECS="$STREAM_EVAL_SPECS" \
    STEPS="$STEPS" \
    BATCH_SIZE="$BATCH_SIZE" \
    LR="$LR" \
    ST_AFTER="$ST_AFTER" \
    CANDIDATE_K="$CANDIDATE_K" \
    DENSE_TOP_K="$DENSE_TOP_K" \
    DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
    QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    FEATURE_K="$FEATURE_K" \
    RETRIEVAL_K="$RETRIEVAL_K" \
    MAX_DF_RATIO="$MAX_DF_RATIO" \
    'bash -s' <<'REMOTE'
set -euo pipefail

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME"
for file in \
    "$STAGE_A_CKPT" \
    "$CLEARML_ENV" \
    "$B0_TRAIN_ROWS/candidate_rows.jsonl" \
    "$B0_EVAL_ROWS/candidate_rows.jsonl"; do
    if [ ! -f "$file" ]; then
        echo "missing required file: $file" >&2
        exit 1
    fi
done

tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
for path in "$TRAIN_ROWS" "$EVAL_ROWS" "$OUTPUT_DIR" "$FULL_EVAL_DIR"; do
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

build_stream_rows() {
    local specs="$1"
    local split_name="$2"
    local output_array_name="$3"
    local -n output_array="$output_array_name"
    IFS="," read -ra items <<< "$specs"
    for item in "${items[@]}"; do
        IFS=":" read -r dataset qrel_split max_queries <<< "$item"
        local safe="${dataset}_${qrel_split}_max${max_queries}"
        local out="$SURFACE_ROOT/$split_name/$safe"
        if [ -f "$out/candidate_rows.jsonl" ]; then
            echo "[m152-b1] reusing $split_name stream rows: $safe"
        else
            echo "[m152-b1] building $split_name stream rows: $safe"
            rm -rf "$out"
            local max_args=()
            if [ "${max_queries:-0}" != "0" ]; then
                max_args+=(--max-queries "$max_queries")
            fi
            python3 scripts/research_sae_build_streaming_dense_qrels_rows.py \
                --beir-root "$BEIR_ROOT" \
                --materialized-root "$MATERIALIZED_ROOT" \
                --dataset "$dataset" \
                --qrel-split "$qrel_split" \
                --output-root "$out" \
                "${max_args[@]}" \
                --candidate-k "$CANDIDATE_K" \
                --dense-top-k "$DENSE_TOP_K" \
                --doc-batch-size "$DOC_BATCH_SIZE" \
                --query-batch-size "$QUERY_BATCH_SIZE" \
                --device cuda \
                --split "$split_name" \
                --source-family "$RUN_NAME:$dataset:$qrel_split"
        fi
        output_array+=(--input-root "$out")
    done
}

train_inputs=(--input-root "$B0_TRAIN_ROWS")
build_stream_rows "$STREAM_TRAIN_SPECS" train train_inputs
python3 scripts/research_sae_merge_candidate_rows.py \
    "${train_inputs[@]}" \
    --output-root "$TRAIN_ROWS" \
    --corpus-root "$SURFACE_ROOT/unused" \
    --source-prefix "$RUN_NAME:train" \
    --split train \
    --write-filtered-corpus

if [ "$STREAM_EVAL_SPECS" = "b0" ]; then
    eval_inputs=(--input-root "$B0_EVAL_ROWS")
else
    eval_inputs=()
    build_stream_rows "$STREAM_EVAL_SPECS" validation eval_inputs
fi
python3 scripts/research_sae_merge_candidate_rows.py \
    "${eval_inputs[@]}" \
    --output-root "$EVAL_ROWS" \
    --corpus-root "$SURFACE_ROOT/unused" \
    --source-prefix "$RUN_NAME:validation" \
    --split validation \
    --write-filtered-corpus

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
    --clearml-project psql_bm25s_sae/M152 \
    --clearml-task-name "$RUN_NAME" \
    --fusion-normalize-sae \
    --weighted-row-sampling \
    --initial-sae-scale 1.0 \
    --initial-bm25-scale 0.35 \
    --loss-recall 1.6 \
    --loss-single-ce 0.10 \
    --loss-multi-ce 1.1 \
    --loss-teacher-kl 0.10 \
    --loss-complement 1.0 \
    --loss-final-hard-pairwise 0.8 \
    --loss-sae-hard-pairwise 0.8 \
    --loss-reconstruction 0.02 \
    --loss-k-budget 0.0 \
    --loss-scale-regularization 0.02 \
    --target-sae-scale 1.0 \
    --target-bm25-scale 0.35 \
    --hard-pairwise-top-negatives 64 \
    --selection-hit-k 20 \
    --selection-hit-weight 1.5 \
    --selection-mrr-weight 1.0 \
    --selection-scale-drift-weight 0.02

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
    -e B0_TRAIN_ROWS="$B0_TRAIN_ROWS" \\
    -e B0_EVAL_ROWS="$B0_EVAL_ROWS" \\
    -e SURFACE_ROOT="$SURFACE_ROOT" \\
    -e TRAIN_ROWS="$TRAIN_ROWS" \\
    -e EVAL_ROWS="$EVAL_ROWS" \\
    -e OUTPUT_DIR="$OUTPUT_DIR" \\
    -e CONTINUITY_EVAL_CORPUS="$CONTINUITY_EVAL_CORPUS" \\
    -e CONTINUITY_EVAL_BASELINE="$CONTINUITY_EVAL_BASELINE" \\
    -e CONTINUITY_BM25_CACHE="$CONTINUITY_BM25_CACHE" \\
    -e FULL_EVAL_DIR="$FULL_EVAL_DIR" \\
    -e STREAM_TRAIN_SPECS="$STREAM_TRAIN_SPECS" \\
    -e STREAM_EVAL_SPECS="$STREAM_EVAL_SPECS" \\
    -e STEPS="$STEPS" \\
    -e BATCH_SIZE="$BATCH_SIZE" \\
    -e LR="$LR" \\
    -e ST_AFTER="$ST_AFTER" \\
    -e CANDIDATE_K="$CANDIDATE_K" \\
    -e DENSE_TOP_K="$DENSE_TOP_K" \\
    -e DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \\
    -e QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \\
    -e FEATURE_K="$FEATURE_K" \\
    -e RETRIEVAL_K="$RETRIEVAL_K" \\
    -e MAX_DF_RATIO="$MAX_DF_RATIO" \\
    -v "$CONTAINER_HOME:/container-home" \\
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \\
    -v "$REPO_DIR:/workspace" \\
    -v "$DIFFSAE_DIR:/diffsae-codex" \\
    -v "$REMOTE_ROOT:$REMOTE_ROOT" \\
    -w /workspace \\
    "$IMAGE" \\
    bash "$JOB_SCRIPT" 2>&1 | tee "$LOG"
HOST
chmod +x "$HOST_SCRIPT"

tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT'"
echo "started $SESSION; log=$LOG"
REMOTE
