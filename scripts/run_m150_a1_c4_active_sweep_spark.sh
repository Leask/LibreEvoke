#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-bm25sae-m150-a1-c4-active-sweep-v1}"
SESSION="${SESSION:-bm25sae_m150_a1_c4_active_sweep_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
EVAL_BASELINE="${EVAL_BASELINE:-$RUNS_ROOT/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-dense-baseline}"
C4_RUN="${C4_RUN:-bm25sae-m150-a1-c4-recall-preserve-v1}"
C4_DIR="${C4_DIR:-$RUNS_ROOT/$C4_RUN}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"

# Keep the first sweep narrow.  The goal is diagnostic: if larger active
# budgets recover Recall@100, the remaining blocker is clipping/fanout.  If not,
# more C0/C3 row mixing is unlikely to help and representation coverage is next.
DOC_ACTIVE_KS="${DOC_ACTIVE_KS:-64,80,96,0}"
QUERY_ACTIVE_KS="${QUERY_ACTIVE_KS:-80,96,0}"
MAX_DF_RATIOS="${MAX_DF_RATIOS:-1.0}"

ssh "$SPARK_HOST" bash -s <<REMOTE
set -euo pipefail
mkdir -p "$LOG_ROOT" "$CONTAINER_HOME"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

tmux new-session -d -s "$SESSION" "docker run --rm \\
    --name $CONTAINER \\
    --gpus all \\
    --ipc=host \\
    --shm-size 8g \\
    --ulimit memlock=-1 \\
    --ulimit stack=67108864 \\
    -e HOME=/container-home \\
    -e EVAL_CORPUS='$EVAL_CORPUS' \\
    -e EVAL_BASELINE='$EVAL_BASELINE' \\
    -e C4_DIR='$C4_DIR' \\
    -e OUTPUT_DIR='$OUTPUT_DIR' \\
    -e DOC_ACTIVE_KS='$DOC_ACTIVE_KS' \\
    -e QUERY_ACTIVE_KS='$QUERY_ACTIVE_KS' \\
    -e MAX_DF_RATIOS='$MAX_DF_RATIOS' \\
    -v $CONTAINER_HOME:/container-home \\
    -v $REPO_DIR:/workspace \\
    -v $DIFFSAE_DIR:/diffsae-codex \\
    -v $REMOTE_ROOT:$REMOTE_ROOT \\
    -w /workspace \\
    $IMAGE \\
    bash -lc '
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \\
        \"\\\$C4_DIR/bm25sae_stageb_best.pt\"
)

python3 scripts/research_sae_m130_fanout_sweep.py \\
    --corpus-root \"\\\$EVAL_CORPUS\" \\
    --checkpoint \"\\\$C4_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"\\\$OUTPUT_DIR\" \\
    --bm25-rankings-cache \"\\\$EVAL_BASELINE/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight \"\\\$SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$BM25_WEIGHT\" \\
    --doc-active-ks \"\\\$DOC_ACTIVE_KS\" \\
    --query-active-ks \"\\\$QUERY_ACTIVE_KS\" \\
    --max-df-ratios \"\\\$MAX_DF_RATIOS\" \\
    --doc-batch-size 2048 \\
    --query-batch-size 64 \\
    --device cuda
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG"
REMOTE
