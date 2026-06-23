#!/usr/bin/env bash

set -euo pipefail

# Run M313 geometry audit for E3 checkpoints. This is separate from m311
# ranking eval because it records atom-usage and latent-only top1000 diagnostics.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

CHECKPOINT_RUN="${CHECKPOINT_RUN:-ii42-rlt-sae-v1-small-latentbm25-stageb-e3-candidate192-sweep2000-v1}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$RUNS_ROOT/$CHECKPOINT_RUN}"
RUN_NAME_PREFIX="${RUN_NAME_PREFIX:-$CHECKPOINT_RUN-official-geometry-audit}"
BASELINE_CHECKPOINT="${BASELINE_CHECKPOINT:-$RUNS_ROOT/ii42-rlt-sae-v1-small-latentbm25-stageb-v1/bm25sae_stageb_best.pt}"

CORPUS_BASE="${CORPUS_BASE:-$RUNS_ROOT/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
STEPS="${STEPS:-500 1000 1500 2000}"

SESSION="${SESSION:-ii42_rlt_sae_v1_small_e3_m313_geometry_audit_v1}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"
HOST_SCRIPT="${HOST_SCRIPT:-$LOG_ROOT/$SESSION.host.sh}"
CONTAINER_PREFIX="${CONTAINER_PREFIX:-$SESSION}"
FORCE="${FORCE:-1}"

DOC_ACTIVE_K="${DOC_ACTIVE_K:-64}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-32}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
TOP_K="${TOP_K:-1000}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE:-2048}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE:-64}"
LATENT_BM25_K1="${LATENT_BM25_K1:-1.2}"
LATENT_BM25_B="${LATENT_BM25_B:-0.75}"
LATENT_BM25_IDF_GAMMA="${LATENT_BM25_IDF_GAMMA:-1.0}"
LATENT_BM25_TF_TRANSFORM="${LATENT_BM25_TF_TRANSFORM:-sqrt}"
LATENT_BM25_QUERY_TRANSFORM="${LATENT_BM25_QUERY_TRANSFORM:-sqrt}"
LATENT_BM25_LENGTH_MODE="${LATENT_BM25_LENGTH_MODE:-sum}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "$LOG_ROOT"

if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "missing checkpoint dir: $CHECKPOINT_DIR" >&2
    exit 1
fi
if [ ! -f "$BASELINE_CHECKPOINT" ]; then
    echo "missing baseline checkpoint: $BASELINE_CHECKPOINT" >&2
    exit 1
fi
if [ ! -d "$DIFFSAE_DIR/src/diffsae" ]; then
    echo "missing diffsae source: $DIFFSAE_DIR/src/diffsae" >&2
    exit 1
fi
for step in $STEPS; do
    checkpoint="$CHECKPOINT_DIR/bm25sae_stageb_step${step}.pt"
    if [ ! -f "$checkpoint" ]; then
        echo "missing step checkpoint: $checkpoint" >&2
        exit 1
    fi
done
for dataset in $DATASETS; do
    corpus_root="$CORPUS_BASE/$dataset"
    for required_file in quality_qrels.json documents.jsonl queries.jsonl; do
        if [ ! -s "$corpus_root/$required_file" ]; then
            echo "missing eval input: $corpus_root/$required_file" >&2
            exit 1
        fi
    done
done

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
export CHECKPOINT_RUN="$CHECKPOINT_RUN"
export CHECKPOINT_DIR="$CHECKPOINT_DIR"
export RUN_NAME_PREFIX="$RUN_NAME_PREFIX"
export BASELINE_CHECKPOINT="$BASELINE_CHECKPOINT"
export CORPUS_BASE="$CORPUS_BASE"
export DATASETS="$DATASETS"
export STEPS="$STEPS"
export SESSION="$SESSION"
export CONTAINER_PREFIX="$CONTAINER_PREFIX"
export FORCE="$FORCE"
export DOC_ACTIVE_K="$DOC_ACTIVE_K"
export QUERY_ACTIVE_K="$QUERY_ACTIVE_K"
export MAX_DF_RATIO="$MAX_DF_RATIO"
export TOP_K="$TOP_K"
export EVAL_DOC_BATCH_SIZE="$EVAL_DOC_BATCH_SIZE"
export EVAL_QUERY_BATCH_SIZE="$EVAL_QUERY_BATCH_SIZE"
export LATENT_BM25_K1="$LATENT_BM25_K1"
export LATENT_BM25_B="$LATENT_BM25_B"
export LATENT_BM25_IDF_GAMMA="$LATENT_BM25_IDF_GAMMA"
export LATENT_BM25_TF_TRANSFORM="$LATENT_BM25_TF_TRANSFORM"
export LATENT_BM25_QUERY_TRANSFORM="$LATENT_BM25_QUERY_TRANSFORM"
export LATENT_BM25_LENGTH_MODE="$LATENT_BM25_LENGTH_MODE"
export DEVICE="$DEVICE"

cd "$REPO_DIR"

for STEP in \$STEPS; do
    CHECKPOINT="\$CHECKPOINT_DIR/bm25sae_stageb_step\${STEP}.pt"
    RUN_NAME="\$RUN_NAME_PREFIX-step\${STEP}"
    OUTPUT_ROOT="\$RUNS_ROOT/\$RUN_NAME"
    OUTPUT_JSON="\$OUTPUT_ROOT/m313_rlt_geometry_audit.json"
    OUTPUT_MD="\$OUTPUT_ROOT/m313_rlt_geometry_audit.md"

    if [ "\$FORCE" != "1" ] && [ -s "\$OUTPUT_JSON" ]; then
        echo "== \$(date -Is) skip completed m313 \$RUN_NAME =="
        continue
    fi
    mkdir -p "\$OUTPUT_ROOT"
    CORPUS_ARGS_TEXT=""
    for DATASET in \$DATASETS; do
        CORPUS_ARGS_TEXT="\$CORPUS_ARGS_TEXT --corpus-root '\$CORPUS_BASE/\$DATASET'"
    done

    CONTAINER="\${CONTAINER_PREFIX}_step\${STEP}"
    docker rm -f "\$CONTAINER" >/dev/null 2>&1 || true
    echo "== \$(date -Is) start m313 \$RUN_NAME =="
    docker run --rm \\
        --name "\$CONTAINER" \\
        --gpus all \\
        --ipc=host \\
        --shm-size 8g \\
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
        -v "\$REPO_DIR":/workspace \\
        -v "\$DIFFSAE_DIR":/diffsae-codex \\
        -v "\$REMOTE_ROOT":"\$REMOTE_ROOT" \\
        -w /workspace \\
        "\$IMAGE" \\
        bash -lc "
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
python3 scripts/research_sae_m313_rlt_geometry_audit.py \\
    --checkpoint '\$CHECKPOINT' \\
    --baseline-checkpoint '\$BASELINE_CHECKPOINT' \\
    \$CORPUS_ARGS_TEXT \\
    --output-json '\$OUTPUT_JSON' \\
    --output-md '\$OUTPUT_MD' \\
    --doc-active-k '\$DOC_ACTIVE_K' \\
    --query-active-k '\$QUERY_ACTIVE_K' \\
    --max-df-ratio '\$MAX_DF_RATIO' \\
    --top-k '\$TOP_K' \\
    --query-batch-size '\$EVAL_QUERY_BATCH_SIZE' \\
    --doc-batch-size '\$EVAL_DOC_BATCH_SIZE' \\
    --latent-bm25-k1 '\$LATENT_BM25_K1' \\
    --latent-bm25-b '\$LATENT_BM25_B' \\
    --latent-bm25-idf-gamma '\$LATENT_BM25_IDF_GAMMA' \\
    --latent-bm25-tf-transform '\$LATENT_BM25_TF_TRANSFORM' \\
    --latent-bm25-query-transform '\$LATENT_BM25_QUERY_TRANSFORM' \\
    --latent-bm25-length-mode '\$LATENT_BM25_LENGTH_MODE' \\
    --device '\$DEVICE'
"
    if [ ! -s "\$OUTPUT_JSON" ]; then
        echo "missing m313 output after run: \$OUTPUT_JSON" >&2
        exit 1
    fi
    echo "== \$(date -Is) done m313 \$RUN_NAME =="
done
EOF

chmod +x "$HOST_SCRIPT"
tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"

echo "started $SESSION"
echo "log=$LOG"
echo "host_script=$HOST_SCRIPT"
echo "checkpoint_dir=$CHECKPOINT_DIR"
echo "run_name_prefix=$RUN_NAME_PREFIX"
echo "steps=$STEPS"
