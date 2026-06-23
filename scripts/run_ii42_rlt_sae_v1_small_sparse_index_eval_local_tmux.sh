#!/usr/bin/env bash

set -euo pipefail

# Full-corpus sparse-index compatibility eval for the RLT-SAE v1 small
# Stage-B canary checkpoint.
#
# This intentionally uses the existing m110 evaluator. It validates the
# trained SAE weights in the production sparse-index path, but it is not the
# final latent-BM25 full-corpus scorer.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

STAGE_B_RUN="${STAGE_B_RUN:-ii42-rlt-sae-v1-small-latentbm25-stageb-v1}"
CHECKPOINT="${CHECKPOINT:-$RUNS_ROOT/$STAGE_B_RUN/bm25sae_stageb_best.pt}"
CORPUS_BASE="${CORPUS_BASE:-$RUNS_ROOT/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"

RUN_NAME="${RUN_NAME:-$STAGE_B_RUN-official-sparse-index-eval}"
SESSION="${SESSION:-ii42_rlt_sae_v1_small_sparse_index_eval_v1}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"
HOST_SCRIPT="${HOST_SCRIPT:-$LOG_ROOT/$SESSION.host.sh}"

DOC_ACTIVE_K="${DOC_ACTIVE_K:-64}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-32}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
TOP_K="${TOP_K:-100}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE:-2048}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE:-64}"
DEVICE="${DEVICE:-cuda}"
FORCE="${FORCE:-0}"

if [ ! -f "$CHECKPOINT" ]; then
    echo "missing checkpoint: $CHECKPOINT" >&2
    exit 1
fi
if [ ! -d "$DIFFSAE_DIR/src/diffsae" ]; then
    echo "missing diffsae source: $DIFFSAE_DIR/src/diffsae" >&2
    exit 1
fi

for dataset in $DATASETS; do
    corpus_root="$CORPUS_BASE/$dataset"
    for required_file in quality_qrels.json documents.jsonl queries.jsonl; do
        if [ ! -s "$corpus_root/$required_file" ]; then
            echo "missing eval input: $corpus_root/$required_file" >&2
            exit 1
        fi
    done
done

mkdir -p "$LOG_ROOT" "$RUNS_ROOT/$RUN_NAME"

if tmux has-session -t "$SESSION" >/dev/null 2>&1; then
    echo "tmux session already exists: $SESSION" >&2
    echo "log=$LOG" >&2
    exit 1
fi

cat >"$HOST_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail

export REMOTE_ROOT="$REMOTE_ROOT"
export REPO_DIR="$REPO_DIR"
export DIFFSAE_DIR="$DIFFSAE_DIR"
export RUNS_ROOT="$RUNS_ROOT"
export IMAGE="$IMAGE"
export CHECKPOINT="$CHECKPOINT"
export CORPUS_BASE="$CORPUS_BASE"
export DATASETS="$DATASETS"
export RUN_NAME="$RUN_NAME"
export SESSION="$SESSION"
export DOC_ACTIVE_K="$DOC_ACTIVE_K"
export QUERY_ACTIVE_K="$QUERY_ACTIVE_K"
export MAX_DF_RATIO="$MAX_DF_RATIO"
export TOP_K="$TOP_K"
export EVAL_DOC_BATCH_SIZE="$EVAL_DOC_BATCH_SIZE"
export EVAL_QUERY_BATCH_SIZE="$EVAL_QUERY_BATCH_SIZE"
export DEVICE="$DEVICE"
export FORCE="$FORCE"

cd "$REPO_DIR"

for DATASET in \$DATASETS; do
    echo "== \$(date -Is) start \$RUN_NAME/\$DATASET =="
    CORPUS_ROOT="\$CORPUS_BASE/\$DATASET"
    WORK_ROOT="\$RUNS_ROOT/\$RUN_NAME/\$DATASET"
    EVAL_JSON="\$WORK_ROOT/eval/m110_full_corpus_index_eval.json"

    if [ "\$FORCE" != "1" ] && [ -s "\$EVAL_JSON" ]; then
        echo "skip completed \$DATASET"
        continue
    fi

    mkdir -p "\$WORK_ROOT/eval"
    SAFE_DATASET=\${DATASET//[^A-Za-z0-9_]/_}
    CONTAINER="\${SESSION}_\${SAFE_DATASET}"
    docker rm -f "\$CONTAINER" >/dev/null 2>&1 || true
    docker run --rm \
        --name "\$CONTAINER" \
        --gpus all \
        --ipc=host \
        --shm-size 8g \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -v "\$REPO_DIR":/workspace \
        -v "\$DIFFSAE_DIR":/diffsae-codex \
        -v "\$REMOTE_ROOT":"\$REMOTE_ROOT" \
        -w /workspace \
        "\$IMAGE" \
        bash -lc "
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py '\$CHECKPOINT'
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
    --corpus-root '\$CORPUS_ROOT' \
    --checkpoint '\$CHECKPOINT' \
    --output-dir '\$WORK_ROOT/eval' \
    --write-rankings \
    --bm25-cache '\$WORK_ROOT/bm25_index_cache.pkl' \
    --score-fusion-sae-weight \"\\\$SAE_WEIGHT\" \
    --score-fusion-bm25-weight \"\\\$BM25_WEIGHT\" \
    --doc-active-k '\$DOC_ACTIVE_K' \
    --query-active-k '\$QUERY_ACTIVE_K' \
    --max-df-ratio '\$MAX_DF_RATIO' \
    --top-k '\$TOP_K' \
    --query-batch-size '\$EVAL_QUERY_BATCH_SIZE' \
    --doc-batch-size '\$EVAL_DOC_BATCH_SIZE' \
    --device '\$DEVICE'
"
    echo "== \$(date -Is) done \$RUN_NAME/\$DATASET =="
done
EOF

chmod +x "$HOST_SCRIPT"
tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"

echo "started $SESSION"
echo "log=$LOG"
echo "host_script=$HOST_SCRIPT"
echo "checkpoint=$CHECKPOINT"
echo "run=$RUNS_ROOT/$RUN_NAME"
echo "datasets=$DATASETS"
