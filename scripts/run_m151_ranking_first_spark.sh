#!/usr/bin/env bash

set -euo pipefail

# M151 tests the reordered M150 path:
# Stage A keeps semantic coverage first, this step restores ranking at a high
# active budget, and only a later Stage C may compress fanout/cost. The run
# intentionally reuses C6 official dense-miss rows so it isolates the training
# objective from corpus-surface rebuild noise.

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

STAGE_A_RUN="${STAGE_A_RUN:-bm25sae-m150-pplx16384k96-stagea-v1}"
ROW_RUN="${ROW_RUN:-bm25sae-m150-a1-c6-official-dense-miss-v1}"
RUN_NAME="${RUN_NAME:-bm25sae-m151-ranking-first-k128-v1}"
SESSION="${SESSION:-bm25sae_m151_ranking_first_k128_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$ROW_RUN-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$ROW_RUN-eval-candidate-rows}"
STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
FULL_EVAL_DIR="${FULL_EVAL_DIR:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval}"
EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
BM25_CACHE="${BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"
BM25_RANKINGS="${BM25_RANKINGS:-$RUNS_ROOT/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-dense-baseline/m110_full_corpus_rankings.jsonl}"

STEPS="${STEPS:-2500}"
BATCH_SIZE="${BATCH_SIZE:-8}"
CANDIDATE_K="${CANDIDATE_K:-160}"
FEATURE_K="${FEATURE_K:-128}"
RETRIEVAL_K="${RETRIEVAL_K:-100}"
ST_AFTER="${ST_AFTER:-1600}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"

TRAIN_EXTRA_ARGS="${TRAIN_EXTRA_ARGS:-\
--fusion-normalize-sae \
--weighted-row-sampling \
--initial-sae-scale 1.0 \
--initial-bm25-scale 0.45 \
--loss-recall 1.2 \
--loss-single-ce 0.2 \
--loss-multi-ce 1.0 \
--loss-teacher-kl 0.25 \
--loss-complement 0.4 \
--loss-final-hard-pairwise 1.2 \
--loss-sae-hard-pairwise 0.8 \
--loss-k-budget 0.0 \
--loss-scale-regularization 0.0 \
--hard-pairwise-top-negatives 48 \
--selection-hit-k 20 \
--selection-hit-weight 1.2 \
--selection-mrr-weight 1.0}"

ssh "$SPARK_HOST" bash -s <<REMOTE
set -euo pipefail

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME"
if [ ! -f "$STAGE_A_CKPT" ]; then
    echo "missing Stage A checkpoint: $STAGE_A_CKPT" >&2
    exit 1
fi
if [ ! -f "$TRAIN_ROWS/candidate_rows.jsonl" ]; then
    echo "missing train rows: $TRAIN_ROWS" >&2
    exit 1
fi
if [ ! -f "$EVAL_ROWS/candidate_rows.jsonl" ]; then
    echo "missing eval rows: $EVAL_ROWS" >&2
    exit 1
fi
if [ ! -f "$BM25_CACHE" ]; then
    echo "missing BM25 cache: $BM25_CACHE" >&2
    exit 1
fi

tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
if [ -d "$OUTPUT_DIR" ]; then
    mv "$OUTPUT_DIR" "$OUTPUT_DIR.backup.\$(date +%Y%m%d-%H%M%S)"
fi
if [ -d "$FULL_EVAL_DIR" ]; then
    mv "$FULL_EVAL_DIR" "$FULL_EVAL_DIR.backup.\$(date +%Y%m%d-%H%M%S)"
fi

tmux new-session -d -s "$SESSION" "docker run --rm \\
    --name $CONTAINER \\
    --gpus all \\
    --ipc=host \\
    --shm-size 8g \\
    --ulimit memlock=-1 \\
    --ulimit stack=67108864 \\
    -e HOME=/container-home \\
    -v $CONTAINER_HOME:/container-home \\
    -v $CLEARML_ENV:/clearml_env.sh:ro \\
    -v $REPO_DIR:/workspace \\
    -v $DIFFSAE_DIR:/diffsae-codex \\
    -v $RUNS_ROOT:$RUNS_ROOT \\
    -w /workspace \\
    $IMAGE \\
    bash -lc '
set -euo pipefail
source /clearml_env.sh || true
export CLEARML_CONFIG_FILE=/container-home/clearml.conf
python3 -m pip install --quiet --user clearml
export PATH=\"\\\$HOME/.local/bin:\\\$PATH\"
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \\
    --train-root \"$TRAIN_ROWS\" \\
    --eval-root \"$EVAL_ROWS\" \\
    --output-dir \"$OUTPUT_DIR\" \\
    --init-checkpoint \"$STAGE_A_CKPT\" \\
    --run-name \"$RUN_NAME\" \\
    --candidate-k \"$CANDIDATE_K\" \\
    --n-features 16384 \\
    --feature-k \"$FEATURE_K\" \\
    --retrieval-k \"$RETRIEVAL_K\" \\
    --steps \"$STEPS\" \\
    --st-after \"$ST_AFTER\" \\
    --batch-size \"$BATCH_SIZE\" \\
    --eval-every 250 \\
    --device cuda \\
    --clearml-project psql_bm25s_sae/M151 \\
    --clearml-task-name \"$RUN_NAME\" \\
    $TRAIN_EXTRA_ARGS

read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \\
        \"$OUTPUT_DIR/bm25sae_stageb_best.pt\"
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"$EVAL_CORPUS\" \\
    --checkpoint \"$OUTPUT_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"$FULL_EVAL_DIR\" \\
    --write-rankings \\
    --bm25-cache \"$BM25_CACHE\" \\
    --score-fusion-sae-weight \"\\\$SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$BM25_WEIGHT\" \\
    --doc-active-k \"$FEATURE_K\" \\
    --query-active-k \"$FEATURE_K\" \\
    --max-df-ratio \"$MAX_DF_RATIO\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda \\
    \$(if [ -f \"$BM25_RANKINGS\" ]; then
        printf -- \"--bm25-rankings-cache %q\" \"$BM25_RANKINGS\"
    fi)

python3 scripts/research_sae_m130_miss_taxonomy.py \\
    --rankings \"$FULL_EVAL_DIR/m110_full_corpus_rankings.jsonl\" \\
    --output \"$FULL_EVAL_DIR/bm25sae_miss_taxonomy.json\"
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG"
REMOTE
