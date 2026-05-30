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

RUN_NAME="${RUN_NAME:-bm25sae-m150-a1-c4-recall-preserve-v1}"
SESSION="${SESSION:-bm25sae_m150_a1_c4_recall_preserve_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

TRAIN_CORPUS="${TRAIN_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-corpus}"
EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
EVAL_BASELINE="${EVAL_BASELINE:-$RUNS_ROOT/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-dense-baseline}"
EVAL_BM25_CACHE="${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"

C0_RUN="${C0_RUN:-bm25sae-m150-pplx16384k96-stagec-c0-m150aware-v1}"
C3_RUN="${C3_RUN:-bm25sae-m150-a1-c3-from-b-v1}"
C0_DIR="${C0_DIR:-$RUNS_ROOT/$C0_RUN}"
C0_TRAIN_ROWS="${C0_TRAIN_ROWS:-$RUNS_ROOT/$C0_RUN-candidate-rows}"
C0_EVAL_ROWS="${C0_EVAL_ROWS:-$RUNS_ROOT/$C0_RUN-eval-candidate-rows}"
C3_TRAIN_ROWS="${C3_TRAIN_ROWS:-$RUNS_ROOT/$C3_RUN-candidate-rows}"
C3_EVAL_ROWS="${C3_EVAL_ROWS:-$RUNS_ROOT/$C3_RUN-eval-candidate-rows}"

MIXED_TRAIN_ROWS="${MIXED_TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
MIXED_EVAL_ROWS="${MIXED_EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
FULL_EVAL="${FULL_EVAL:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval-doc64-q80}"

STEPS="${STEPS:-2800}"
BATCH_SIZE="${BATCH_SIZE:-12}"
LR="${LR:-1.0e-5}"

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
    -e EVAL_BASELINE='$EVAL_BASELINE' \\
    -e EVAL_BM25_CACHE='$EVAL_BM25_CACHE' \\
    -e C0_DIR='$C0_DIR' \\
    -e C0_TRAIN_ROWS='$C0_TRAIN_ROWS' \\
    -e C0_EVAL_ROWS='$C0_EVAL_ROWS' \\
    -e C3_TRAIN_ROWS='$C3_TRAIN_ROWS' \\
    -e C3_EVAL_ROWS='$C3_EVAL_ROWS' \\
    -e MIXED_TRAIN_ROWS='$MIXED_TRAIN_ROWS' \\
    -e MIXED_EVAL_ROWS='$MIXED_EVAL_ROWS' \\
    -e OUTPUT_DIR='$OUTPUT_DIR' \\
    -e FULL_EVAL='$FULL_EVAL' \\
    -e RUN_NAME='$RUN_NAME' \\
    -e STEPS='$STEPS' \\
    -e BATCH_SIZE='$BATCH_SIZE' \\
    -e LR='$LR' \\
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

# C4 is intentionally conservative: keep C0 as the initialization and mix in
# C3 miss-aware rows without weighted-row sampling.  C3 proved ranking signal,
# but its high hard-negative pressure damaged top-100 recall.
python3 scripts/research_sae_merge_candidate_rows.py \\
    --input-root \"\\\$C0_TRAIN_ROWS\" \\
    --input-root \"\\\$C3_TRAIN_ROWS\" \\
    --output-root \"\\\$MIXED_TRAIN_ROWS\" \\
    --corpus-root \"\\\$TRAIN_CORPUS\" \\
    --source-prefix \"\\\$RUN_NAME\" \\
    --split train

python3 scripts/research_sae_merge_candidate_rows.py \\
    --input-root \"\\\$C0_EVAL_ROWS\" \\
    --input-root \"\\\$C3_EVAL_ROWS\" \\
    --output-root \"\\\$MIXED_EVAL_ROWS\" \\
    --corpus-root \"\\\$EVAL_CORPUS\" \\
    --source-prefix \"\\\$RUN_NAME\" \\
    --split validation

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \\
    --train-root \"\\\$MIXED_TRAIN_ROWS\" \\
    --eval-root \"\\\$MIXED_EVAL_ROWS\" \\
    --output-dir \"\\\$OUTPUT_DIR\" \\
    --init-checkpoint \"\\\$C0_DIR/bm25sae_stageb_best.pt\" \\
    --run-name \"\\\$RUN_NAME\" \\
    --candidate-k 160 \\
    --n-features 16384 \\
    --feature-k 96 \\
    --retrieval-k 20 \\
    --steps \"\\\$STEPS\" \\
    --st-after 1900 \\
    --batch-size \"\\\$BATCH_SIZE\" \\
    --lr \"\\\$LR\" \\
    --loss-recall 1.5 \\
    --loss-single-ce 0.12 \\
    --loss-multi-ce 0.7 \\
    --loss-teacher-kl 0.25 \\
    --loss-complement 0.38 \\
    --loss-reconstruction 0.02 \\
    --loss-k-budget 0.001 \\
    --loss-scale-regularization 0.16 \\
    --target-sae-scale 1.0 \\
    --target-bm25-scale 0.5 \\
    --fusion-normalize-sae \\
    --initial-sae-scale 1.0 \\
    --initial-bm25-scale 0.5 \\
    --selection-hit-k 20 \\
    --selection-hit-weight 2.0 \\
    --selection-mrr-weight 0.6 \\
    --selection-scale-drift-weight 0.12 \\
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
