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

RUN_NAME="${RUN_NAME:-bm25sae-m150-a1-c3-from-b-v1}"
SESSION="${SESSION:-bm25sae_m150_a1_c3_from_b_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

TRAIN_CORPUS="${TRAIN_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-corpus}"
EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
TRAIN_BASELINE="${TRAIN_BASELINE:-$RUNS_ROOT/m130-pplx-all-data-dense-baseline}"
EVAL_BASELINE="${EVAL_BASELINE:-$RUNS_ROOT/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-dense-baseline}"
TRAIN_BM25_CACHE="${TRAIN_BM25_CACHE:-$TRAIN_CORPUS/bm25_index_cache.pkl}"
EVAL_BM25_CACHE="${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"

STAGE_B_RUN="${STAGE_B_RUN:-bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1}"
STAGE_B_DIR="${STAGE_B_DIR:-$RUNS_ROOT/$STAGE_B_RUN}"
TRAIN_FULL="${TRAIN_FULL:-$RUNS_ROOT/$RUN_NAME-stageb-train-full-corpus}"
EVAL_FULL="${EVAL_FULL:-$RUNS_ROOT/$RUN_NAME-stageb-eval-full-corpus}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
FULL_EVAL="${FULL_EVAL:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval-doc64-q80}"

STEPS="${STEPS:-4500}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LR="${LR:-1.5e-5}"
ST_AFTER="${ST_AFTER:-3000}"
CANDIDATE_K="${CANDIDATE_K:-160}"
SOURCE_TOP_K="${SOURCE_TOP_K:-300}"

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
    -e TRAIN_CORPUS='$TRAIN_CORPUS' \\
    -e EVAL_CORPUS='$EVAL_CORPUS' \\
    -e TRAIN_BASELINE='$TRAIN_BASELINE' \\
    -e EVAL_BASELINE='$EVAL_BASELINE' \\
    -e TRAIN_BM25_CACHE='$TRAIN_BM25_CACHE' \\
    -e EVAL_BM25_CACHE='$EVAL_BM25_CACHE' \\
    -e STAGE_B_DIR='$STAGE_B_DIR' \\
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
    -e ST_AFTER='$ST_AFTER' \\
    -e CANDIDATE_K='$CANDIDATE_K' \\
    -e SOURCE_TOP_K='$SOURCE_TOP_K' \\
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

# Build rows from the normalized Stage-B checkpoint, not from C0/C1/C2.  The
# row surface is intentionally full-corpus and miss-aware: high-ranked false
# positives stay early, and dense/score-low misses are sampled more often.
python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"\\\$TRAIN_CORPUS\" \\
    --checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"\\\$TRAIN_FULL\" \\
    --write-rankings \\
    --bm25-cache \"\\\$TRAIN_BM25_CACHE\" \\
    --bm25-rankings-cache \"\\\$TRAIN_BASELINE/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight 1.0 \\
    --score-fusion-bm25-weight 0.5 \\
    --doc-active-k 0 \\
    --query-active-k 0 \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"\\\$EVAL_CORPUS\" \\
    --checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"\\\$EVAL_FULL\" \\
    --write-rankings \\
    --bm25-cache \"\\\$EVAL_BM25_CACHE\" \\
    --bm25-rankings-cache \"\\\$EVAL_BASELINE/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight 1.0 \\
    --score-fusion-bm25-weight 0.5 \\
    --doc-active-k 0 \\
    --query-active-k 0 \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
    --embedding-root \"\\\$TRAIN_CORPUS\" \\
    --rankings \"\\\$TRAIN_FULL/m110_full_corpus_rankings.jsonl\" \\
    --output-root \"\\\$TRAIN_ROWS\" \\
    --candidate-k \"\\\$CANDIDATE_K\" \\
    --source-top-k \"\\\$SOURCE_TOP_K\" \\
    --split train \\
    --source-family \"\\\$RUN_NAME\" \\
    --teacher-dense-weight 0.2 \\
    --teacher-fusion-rank-weight 0.2 \\
    --teacher-bm25-rank-weight 0.2 \\
    --teacher-bm25-sae-rank-weight 1.0 \\
    --teacher-sae-rank-weight 0.1 \\
    --keep-hard-negative-order \\
    --row-weight-bm25-sae-hit 1.0 \\
    --row-weight-dense-miss 2.5 \\
    --row-weight-score-low 2.0 \\
    --row-weight-not-retrieved 0.5

python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
    --embedding-root \"\\\$EVAL_CORPUS\" \\
    --rankings \"\\\$EVAL_FULL/m110_full_corpus_rankings.jsonl\" \\
    --output-root \"\\\$EVAL_ROWS\" \\
    --candidate-k \"\\\$CANDIDATE_K\" \\
    --source-top-k \"\\\$SOURCE_TOP_K\" \\
    --split validation \\
    --source-family \"\\\$RUN_NAME\" \\
    --teacher-dense-weight 0.2 \\
    --teacher-fusion-rank-weight 0.2 \\
    --teacher-bm25-rank-weight 0.2 \\
    --teacher-bm25-sae-rank-weight 1.0 \\
    --teacher-sae-rank-weight 0.1 \\
    --keep-hard-negative-order \\
    --row-weight-bm25-sae-hit 1.0 \\
    --row-weight-dense-miss 2.5 \\
    --row-weight-score-low 2.0 \\
    --row-weight-not-retrieved 0.5

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \\
    --train-root \"\\\$TRAIN_ROWS\" \\
    --eval-root \"\\\$EVAL_ROWS\" \\
    --output-dir \"\\\$OUTPUT_DIR\" \\
    --init-checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
    --run-name \"\\\$RUN_NAME\" \\
    --candidate-k \"\\\$CANDIDATE_K\" \\
    --n-features 16384 \\
    --feature-k 96 \\
    --retrieval-k 20 \\
    --steps \"\\\$STEPS\" \\
    --st-after \"\\\$ST_AFTER\" \\
    --batch-size \"\\\$BATCH_SIZE\" \\
    --lr \"\\\$LR\" \\
    --weighted-row-sampling \\
    --loss-recall 1.2 \\
    --loss-single-ce 0.25 \\
    --loss-multi-ce 0.9 \\
    --loss-teacher-kl 0.25 \\
    --loss-complement 0.65 \\
    --loss-reconstruction 0.02 \\
    --loss-k-budget 0.001 \\
    --loss-scale-regularization 0.12 \\
    --target-sae-scale 1.0 \\
    --target-bm25-scale 0.5 \\
    --fusion-normalize-sae \\
    --initial-sae-scale 1.0 \\
    --initial-bm25-scale 0.5 \\
    --selection-hit-k 20 \\
    --selection-hit-weight 1.4 \\
    --selection-mrr-weight 1.0 \\
    --selection-scale-drift-weight 0.08 \\
    --eval-every 250 \\
    --device cuda \\
    --clearml-project psql_bm25s_sae/M150 \\
    --clearml-task-name \"\\\$RUN_NAME\"

read SAE_WEIGHT BM25_WEIGHT < <(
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
    --score-fusion-sae-weight \"\\\$SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$BM25_WEIGHT\" \\
    --doc-active-k 64 \\
    --query-active-k 80 \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m130_miss_taxonomy.py \\
    --rankings \"\\\$FULL_EVAL/m110_full_corpus_rankings.jsonl\" \\
    --output \"\\\$FULL_EVAL/bm25sae_miss_taxonomy.json\"
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG"
REMOTE
