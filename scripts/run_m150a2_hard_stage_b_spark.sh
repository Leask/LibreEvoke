#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-bm25sae-m150a2-hard-stageb-v1}"
SESSION="${SESSION:-bm25sae_m150a2_hard_stageb_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

STAGEA_RUN="${STAGEA_RUN:-bm25sae-m150a2-pplx16384k96-stagea-v1}"
STAGEA_DIR="${STAGEA_DIR:-$RUNS_ROOT/$STAGEA_RUN}"
STAGEA_CKPT="${STAGEA_CKPT:-$STAGEA_DIR/bm25sae_stagea_best.pt}"

TRAIN_CORPUS="${TRAIN_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-corpus}"
EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
TRAIN_BASELINE="${TRAIN_BASELINE:-$RUNS_ROOT/m130-pplx-all-data-dense-baseline}"
EVAL_BASELINE="${EVAL_BASELINE:-$RUNS_ROOT/bm25sae-m150a2-pplx16384k96-stageb-from-best-v1-dense-baseline}"

TRAIN_BM25_CACHE="${TRAIN_BM25_CACHE:-$RUNS_ROOT/m150a2-train-bm25-cache/bm25_index_cache.pkl}"
EVAL_BM25_CACHE="${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"

A2_RANKING_DOC_ACTIVE_K="${A2_RANKING_DOC_ACTIVE_K:-64}"
A2_RANKING_QUERY_ACTIVE_K="${A2_RANKING_QUERY_ACTIVE_K:-80}"
A2_RANKING_SAE_WEIGHT="${A2_RANKING_SAE_WEIGHT:-1.25}"
A2_RANKING_BM25_WEIGHT="${A2_RANKING_BM25_WEIGHT:-1.0}"

TRAIN_FULL="${TRAIN_FULL:-$RUNS_ROOT/$RUN_NAME-stagea-train-full-corpus}"
EVAL_FULL="${EVAL_FULL:-$RUNS_ROOT/$RUN_NAME-stagea-eval-full-corpus}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
FULL_EVAL="${FULL_EVAL:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval-doc64-q80}"

STEPS="${STEPS:-3500}"
BATCH_SIZE="${BATCH_SIZE:-12}"
LR="${LR:-2.0e-5}"

ssh "$SPARK_HOST" bash -s <<REMOTE
set -euo pipefail
mkdir -p "$LOG_ROOT" "$CONTAINER_HOME" "$(dirname "$TRAIN_BM25_CACHE")"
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
    -e STAGEA_CKPT='$STAGEA_CKPT' \\
    -e TRAIN_CORPUS='$TRAIN_CORPUS' \\
    -e EVAL_CORPUS='$EVAL_CORPUS' \\
    -e TRAIN_BASELINE='$TRAIN_BASELINE' \\
    -e EVAL_BASELINE='$EVAL_BASELINE' \\
    -e TRAIN_BM25_CACHE='$TRAIN_BM25_CACHE' \\
    -e EVAL_BM25_CACHE='$EVAL_BM25_CACHE' \\
    -e TRAIN_FULL='$TRAIN_FULL' \\
    -e EVAL_FULL='$EVAL_FULL' \\
    -e TRAIN_ROWS='$TRAIN_ROWS' \\
    -e EVAL_ROWS='$EVAL_ROWS' \\
    -e OUTPUT_DIR='$OUTPUT_DIR' \\
    -e FULL_EVAL='$FULL_EVAL' \\
    -e RUN_NAME='$RUN_NAME' \\
    -e STEPS='$STEPS' \\
    -e BATCH_SIZE='$BATCH_SIZE' \\
    -e LR='$LR' \\
    -e A2_RANKING_DOC_ACTIVE_K='$A2_RANKING_DOC_ACTIVE_K' \\
    -e A2_RANKING_QUERY_ACTIVE_K='$A2_RANKING_QUERY_ACTIVE_K' \\
    -e A2_RANKING_SAE_WEIGHT='$A2_RANKING_SAE_WEIGHT' \\
    -e A2_RANKING_BM25_WEIGHT='$A2_RANKING_BM25_WEIGHT' \\
    -v $CONTAINER_HOME:/container-home \\
    -v $REPO_DIR:/workspace \\
    -v $DIFFSAE_DIR:/diffsae-codex \\
    -v $REMOTE_ROOT:$REMOTE_ROOT \\
    -v $CLEARML_ENV:/clearml_env.sh:ro \\
    -w /workspace \\
    $IMAGE \\
    bash -lc '
set -euo pipefail
source /clearml_env.sh || true
export CLEARML_CONFIG_FILE=/container-home/clearml.conf
python3 -m pip install --quiet --user clearml
export PATH=\"\\\$HOME/.local/bin:\\\$PATH\"
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

if [ ! -f \"\\\$TRAIN_FULL/m110_full_corpus_rankings.jsonl\" ]; then
    python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
        --corpus-root \"\\\$TRAIN_CORPUS\" \\
        --checkpoint \"\\\$STAGEA_CKPT\" \\
        --output-dir \"\\\$TRAIN_FULL\" \\
        --write-rankings \\
        --bm25-cache \"\\\$TRAIN_BM25_CACHE\" \\
        --bm25-rankings-cache \"\\\$TRAIN_BASELINE/m110_full_corpus_rankings.jsonl\" \\
        --score-fusion-sae-weight \"\\\$A2_RANKING_SAE_WEIGHT\" \\
        --score-fusion-bm25-weight \"\\\$A2_RANKING_BM25_WEIGHT\" \\
        --doc-active-k \"\\\$A2_RANKING_DOC_ACTIVE_K\" \\
        --query-active-k \"\\\$A2_RANKING_QUERY_ACTIVE_K\" \\
        --query-batch-size 64 \\
        --doc-batch-size 2048 \\
        --device cuda
fi

if [ ! -f \"\\\$EVAL_FULL/m110_full_corpus_rankings.jsonl\" ]; then
    python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
        --corpus-root \"\\\$EVAL_CORPUS\" \\
        --checkpoint \"\\\$STAGEA_CKPT\" \\
        --output-dir \"\\\$EVAL_FULL\" \\
        --write-rankings \\
        --bm25-cache \"\\\$EVAL_BM25_CACHE\" \\
        --bm25-rankings-cache \"\\\$EVAL_BASELINE/m110_full_corpus_rankings.jsonl\" \\
        --score-fusion-sae-weight \"\\\$A2_RANKING_SAE_WEIGHT\" \\
        --score-fusion-bm25-weight \"\\\$A2_RANKING_BM25_WEIGHT\" \\
        --doc-active-k \"\\\$A2_RANKING_DOC_ACTIVE_K\" \\
        --query-active-k \"\\\$A2_RANKING_QUERY_ACTIVE_K\" \\
        --query-batch-size 64 \\
        --doc-batch-size 2048 \\
        --device cuda
fi

python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
    --embedding-root \"\\\$TRAIN_CORPUS\" \\
    --rankings \"\\\$TRAIN_FULL/m110_full_corpus_rankings.jsonl\" \\
    --output-root \"\\\$TRAIN_ROWS\" \\
    --candidate-k 120 \\
    --source-top-k 200 \\
    --split train \\
    --source-family \"\\\$RUN_NAME\" \\
    --keep-hard-negative-order \\
    --teacher-dense-weight 0.5 \\
    --teacher-fusion-rank-weight 0.2 \\
    --teacher-bm25-rank-weight 0.1 \\
    --teacher-bm25-sae-rank-weight 1.0 \\
    --teacher-sae-rank-weight 0.3 \\
    --row-weight-bm25-sae-hit 0.7 \\
    --row-weight-dense-miss 3.0 \\
    --row-weight-score-low 2.5 \\
    --row-weight-not-retrieved 0.3

python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
    --embedding-root \"\\\$EVAL_CORPUS\" \\
    --rankings \"\\\$EVAL_FULL/m110_full_corpus_rankings.jsonl\" \\
    --output-root \"\\\$EVAL_ROWS\" \\
    --candidate-k 120 \\
    --source-top-k 200 \\
    --split validation \\
    --source-family \"\\\$RUN_NAME\" \\
    --keep-hard-negative-order \\
    --teacher-dense-weight 0.5 \\
    --teacher-fusion-rank-weight 0.2 \\
    --teacher-bm25-rank-weight 0.1 \\
    --teacher-bm25-sae-rank-weight 1.0 \\
    --teacher-sae-rank-weight 0.3 \\
    --row-weight-bm25-sae-hit 0.7 \\
    --row-weight-dense-miss 3.0 \\
    --row-weight-score-low 2.5 \\
    --row-weight-not-retrieved 0.3

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \\
    --train-root \"\\\$TRAIN_ROWS\" \\
    --eval-root \"\\\$EVAL_ROWS\" \\
    --output-dir \"\\\$OUTPUT_DIR\" \\
    --init-checkpoint \"\\\$STAGEA_CKPT\" \\
    --run-name \"\\\$RUN_NAME\" \\
    --candidate-k 120 \\
    --n-features 16384 \\
    --feature-k 96 \\
    --steps \"\\\$STEPS\" \\
    --st-after 2600 \\
    --batch-size \"\\\$BATCH_SIZE\" \\
    --lr \"\\\$LR\" \\
    --fusion-normalize-sae \\
    --initial-sae-scale \"\\\$A2_RANKING_SAE_WEIGHT\" \\
    --initial-bm25-scale \"\\\$A2_RANKING_BM25_WEIGHT\" \\
    --weighted-row-sampling \\
    --selection-hit-k 20 \\
    --selection-hit-weight 0.6 \\
    --selection-mrr-weight 1.0 \\
    --loss-teacher-kl 0.35 \\
    --loss-complement 0.6 \\
    --loss-k-budget 0.002 \\
    --eval-every 250 \\
    --device cuda \\
    --clearml-project psql_bm25s_sae/M150 \\
    --clearml-task-name \"\\\$RUN_NAME\"

read STAGEB_SAE_WEIGHT STAGEB_BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \\
        \"\\\$OUTPUT_DIR/bm25sae_stageb_best.pt\"
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"\\\$EVAL_CORPUS\" \\
    --checkpoint \"\\\$OUTPUT_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"\\\$FULL_EVAL\" \\
    --write-rankings \\
    --bm25-cache \"\\\$EVAL_BM25_CACHE\" \\
    --bm25-rankings-cache \"\\\$EVAL_BASELINE/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight \"\\\$STAGEB_SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$STAGEB_BM25_WEIGHT\" \\
    --doc-active-k \"\\\$A2_RANKING_DOC_ACTIVE_K\" \\
    --query-active-k \"\\\$A2_RANKING_QUERY_ACTIVE_K\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m130_miss_taxonomy.py \\
    --rankings \"\\\$FULL_EVAL/m110_full_corpus_rankings.jsonl\" \\
    --output \"\\\$FULL_EVAL/bm25sae_miss_taxonomy.json\"
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG"
REMOTE

