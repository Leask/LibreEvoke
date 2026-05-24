#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-huoju@100.123.2.95}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
REPO_DIR=${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}
DIFFSAE_DIR=${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}
RUNS_ROOT=${RUNS_ROOT:-$REMOTE_ROOT/runs}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}

SESSION=${SESSION:-bm25sae_final_gate_v2}
CONTAINER=${CONTAINER:-bm25sae_final_gate_v2}
LOG=${LOG:-$REMOTE_ROOT/logs/bm25sae_final_gate_v2.log}

EVAL_CORPUS=${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}
STAGE_B_DIR=${STAGE_B_DIR:-$RUNS_ROOT/bm25sae-pplx16384k96-stageb-v2}
STAGE_B_EVAL=${STAGE_B_EVAL:-$RUNS_ROOT/bm25sae-pplx16384k96-stageb-v2-full-corpus-eval}
BASELINE=${BASELINE:-$RUNS_ROOT/bm25sae-pplx-all-data-eval-dense-baseline}
BM25_CACHE=${BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}

ssh "$SPARK_HOST" bash -s <<REMOTE
set -euo pipefail
mkdir -p "$REMOTE_ROOT/logs"
rm -rf "$STAGE_B_EVAL"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

tmux new-session -d -s "$SESSION" "docker run --rm \\
    --name $CONTAINER \\
    --gpus all \\
    --shm-size 8g \\
    -e EVAL_CORPUS='$EVAL_CORPUS' \\
    -e STAGE_B_DIR='$STAGE_B_DIR' \\
    -e STAGE_B_EVAL='$STAGE_B_EVAL' \\
    -e BASELINE='$BASELINE' \\
    -e BM25_CACHE='$BM25_CACHE' \\
    -v $REPO_DIR:/workspace \\
    -v $DIFFSAE_DIR:/diffsae-codex \\
    -v $REMOTE_ROOT:$REMOTE_ROOT \\
    -w /workspace \\
    $IMAGE \\
    bash -lc '
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
read SAE_WEIGHT BM25_WEIGHT < <(python3 scripts/research_sae_checkpoint_scales.py "\$STAGE_B_DIR/bm25sae_stageb_best.pt")
python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"\\\$EVAL_CORPUS\" \\
    --checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"\\\$STAGE_B_EVAL\" \\
    --write-rankings \\
    --bm25-cache \"\\\$BM25_CACHE\" \\
    --bm25-rankings-cache \"\\\$BASELINE/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight \"\\\$SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$BM25_WEIGHT\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda
python3 scripts/research_sae_m130_miss_taxonomy.py \\
    --rankings \"\\\$STAGE_B_EVAL/m110_full_corpus_rankings.jsonl\" \\
    --output \"\\\$STAGE_B_EVAL/bm25sae_miss_taxonomy.json\"
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG"
REMOTE
