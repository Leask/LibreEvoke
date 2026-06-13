#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-spark-1}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
REPO_DIR=${REPO_DIR:-/home/huoju/Work/II-42-dev-official-eval}
DIFFSAE_DIR=${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}
IMAGE=${IMAGE:-leask/psql-bm25s-sae:pytorch26.03}

WORK_ROOT=${WORK_ROOT:?WORK_ROOT is required}
CHECKPOINT=${CHECKPOINT:?CHECKPOINT is required}
SESSION=${SESSION:-ii42_sharded_eval_dataset_v1}
LOG=${LOG:-$REMOTE_ROOT/logs/${SESSION}.log}
SHARDS=${SHARDS:-8}
MAX_PARALLEL=${MAX_PARALLEL:-4}
DOC_ACTIVE_K=${DOC_ACTIVE_K:-96}
QUERY_ACTIVE_K=${QUERY_ACTIVE_K:-96}
MAX_DF_RATIO=${MAX_DF_RATIO:-0.12}
TOP_K=${TOP_K:-100}
DOC_BATCH_SIZE=${DOC_BATCH_SIZE:-4096}
SAE_DOC_BATCH_SIZE=${SAE_DOC_BATCH_SIZE:-4096}
QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE:-64}
DEVICE=${DEVICE:-cuda}
SAE_WEIGHT=${SAE_WEIGHT:-1.0}
BM25_WEIGHT=${BM25_WEIGHT:-1.0}

ssh "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    DIFFSAE_DIR="$DIFFSAE_DIR" \
    IMAGE="$IMAGE" \
    WORK_ROOT="$WORK_ROOT" \
    CHECKPOINT="$CHECKPOINT" \
    SESSION="$SESSION" \
    LOG="$LOG" \
    SHARDS="$SHARDS" \
    MAX_PARALLEL="$MAX_PARALLEL" \
    DOC_ACTIVE_K="$DOC_ACTIVE_K" \
    QUERY_ACTIVE_K="$QUERY_ACTIVE_K" \
    MAX_DF_RATIO="$MAX_DF_RATIO" \
    TOP_K="$TOP_K" \
    DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
    SAE_DOC_BATCH_SIZE="$SAE_DOC_BATCH_SIZE" \
    QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    DEVICE="$DEVICE" \
    SAE_WEIGHT="$SAE_WEIGHT" \
    BM25_WEIGHT="$BM25_WEIGHT" \
    bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$REMOTE_ROOT/logs" "$REMOTE_ROOT/tmp"
RUN_SCRIPT="$REMOTE_ROOT/tmp/${SESSION}.sh"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true

cat >"$RUN_SCRIPT" <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$REPO_DIR/scripts:$DIFFSAE_DIR/src:${PYTHONPATH:-}"
SHARD_ROOT="$WORK_ROOT/query_shards"

python3 "$REPO_DIR/scripts/research_sae_shard_eval_corpus.py" \
    --corpus-root "$WORK_ROOT" \
    --output-root "$SHARD_ROOT" \
    --num-shards "$SHARDS"

if [ -f "$WORK_ROOT/bm25_rankings_cache.jsonl" ]; then
    for shard_dir in "$SHARD_ROOT"/shard-*; do
        ln -sf "$WORK_ROOT/bm25_rankings_cache.jsonl" \
            "$shard_dir/bm25_rankings_cache.jsonl"
    done
fi

run_shard() {
    local shard_dir="$1"
    local shard_name
    shard_name=$(basename "$shard_dir")
    local container="${SESSION}_${shard_name}"
    docker rm -f "$container" >/dev/null 2>&1 || true
    docker run --rm \
        --name "$container" \
        --gpus all \
        --shm-size 8g \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -e SHARD_DIR="$shard_dir" \
        -e CHECKPOINT="$CHECKPOINT" \
        -e SAE_WEIGHT="$SAE_WEIGHT" \
        -e BM25_WEIGHT="$BM25_WEIGHT" \
        -e DOC_ACTIVE_K="$DOC_ACTIVE_K" \
        -e QUERY_ACTIVE_K="$QUERY_ACTIVE_K" \
        -e MAX_DF_RATIO="$MAX_DF_RATIO" \
        -e TOP_K="$TOP_K" \
        -e DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
        -e SAE_DOC_BATCH_SIZE="$SAE_DOC_BATCH_SIZE" \
        -e QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
        -e DEVICE="$DEVICE" \
        -v "$REPO_DIR:/workspace" \
        -v "$DIFFSAE_DIR:/diffsae-codex" \
        -v "$REMOTE_ROOT:$REMOTE_ROOT" \
        -w /workspace \
        "$IMAGE" \
        bash -lc '
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
BM25_RANKINGS_ARG=()
if [ -f "$SHARD_DIR/bm25_rankings_cache.jsonl" ]; then
    BM25_RANKINGS_ARG=(
        --bm25-rankings-cache "$SHARD_DIR/bm25_rankings_cache.jsonl"
    )
fi
python3 scripts/research_sae_m110_streaming_full_corpus_eval.py \
    --corpus-root "$SHARD_DIR" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$SHARD_DIR/eval" \
    --write-rankings \
    "${BM25_RANKINGS_ARG[@]}" \
    --score-fusion-sae-weight "$SAE_WEIGHT" \
    --score-fusion-bm25-weight "$BM25_WEIGHT" \
    --doc-active-k "$DOC_ACTIVE_K" \
    --query-active-k "$QUERY_ACTIVE_K" \
    --max-df-ratio "$MAX_DF_RATIO" \
    --top-k "$TOP_K" \
    --query-batch-size "$QUERY_BATCH_SIZE" \
    --doc-batch-size "$DOC_BATCH_SIZE" \
    --sae-doc-batch-size "$SAE_DOC_BATCH_SIZE" \
    --device "$DEVICE"
'
}

running=0
for shard_dir in "$SHARD_ROOT"/shard-*; do
    echo "== $(date -Is) start $(basename "$shard_dir") =="
    run_shard "$shard_dir" &
    running=$((running + 1))
    if [ "$running" -ge "$MAX_PARALLEL" ]; then
        wait -n
        running=$((running - 1))
    fi
done
wait

python3 "$REPO_DIR/scripts/collect_research_sae_sharded_eval.py" \
    --shard-root "$SHARD_ROOT" \
    --output-dir "$WORK_ROOT/eval" \
    --write-rankings
SCRIPT

chmod +x "$RUN_SCRIPT"
tmux new-session -d -s "$SESSION" \
    "env REMOTE_ROOT='$REMOTE_ROOT' REPO_DIR='$REPO_DIR' \
DIFFSAE_DIR='$DIFFSAE_DIR' IMAGE='$IMAGE' WORK_ROOT='$WORK_ROOT' \
CHECKPOINT='$CHECKPOINT' SESSION='$SESSION' SHARDS='$SHARDS' \
MAX_PARALLEL='$MAX_PARALLEL' DOC_ACTIVE_K='$DOC_ACTIVE_K' \
QUERY_ACTIVE_K='$QUERY_ACTIVE_K' MAX_DF_RATIO='$MAX_DF_RATIO' \
TOP_K='$TOP_K' DOC_BATCH_SIZE='$DOC_BATCH_SIZE' \
SAE_DOC_BATCH_SIZE='$SAE_DOC_BATCH_SIZE' QUERY_BATCH_SIZE='$QUERY_BATCH_SIZE' \
DEVICE='$DEVICE' SAE_WEIGHT='$SAE_WEIGHT' BM25_WEIGHT='$BM25_WEIGHT' \
bash '$RUN_SCRIPT' 2>&1 | tee '$LOG'"
echo "started $SESSION; log=$LOG"
REMOTE
