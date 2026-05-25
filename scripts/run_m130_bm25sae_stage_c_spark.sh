#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-huoju@100.123.2.95}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
REPO_DIR=${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}
DIFFSAE_DIR=${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}
RUNS_ROOT=${RUNS_ROOT:-$REMOTE_ROOT/runs}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}

SESSION=${SESSION:-bm25sae_stage_c_v1}
CONTAINER=${CONTAINER:-bm25sae_stage_c_v1}
LOG=${LOG:-$REMOTE_ROOT/logs/bm25sae_stage_c_v1.log}

TRAIN_CORPUS=${TRAIN_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-corpus}
EVAL_CORPUS=${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}
TRAIN_BASELINE=${TRAIN_BASELINE:-$RUNS_ROOT/m130-pplx-all-data-dense-baseline}
EVAL_BASELINE=${EVAL_BASELINE:-$RUNS_ROOT/bm25sae-pplx-all-data-eval-dense-baseline}
TRAIN_BM25_CACHE=${TRAIN_BM25_CACHE:-$TRAIN_CORPUS/bm25_index_cache.pkl}
EVAL_BM25_CACHE=${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}

STAGE_B_DIR=${STAGE_B_DIR:-$RUNS_ROOT/bm25sae-pplx16384k96-stageb-v2}
STAGE_B_EVAL=${STAGE_B_EVAL:-$RUNS_ROOT/bm25sae-pplx16384k96-stageb-v2-full-corpus-eval}
STAGE_B_TRAIN_FULL=${STAGE_B_TRAIN_FULL:-$RUNS_ROOT/bm25sae-pplx16384k96-stageb-v2-train-full-corpus}

STAGE_C_TRAIN=${STAGE_C_TRAIN:-$RUNS_ROOT/bm25sae-pplx16384k96-stagec-v1-candidate-rows}
STAGE_C_EVAL_ROWS=${STAGE_C_EVAL_ROWS:-$RUNS_ROOT/bm25sae-pplx16384k96-stagec-v1-eval-candidate-rows}
STAGE_C_DIR=${STAGE_C_DIR:-$RUNS_ROOT/bm25sae-pplx16384k96-stagec-v1}
STAGE_C_EVAL=${STAGE_C_EVAL:-$RUNS_ROOT/bm25sae-pplx16384k96-stagec-v1-full-corpus-eval}
STAGE_C_DOC_ACTIVE_K=${STAGE_C_DOC_ACTIVE_K:-64}
STAGE_C_QUERY_ACTIVE_K=${STAGE_C_QUERY_ACTIVE_K:-80}

ssh "$SPARK_HOST" bash -s <<REMOTE
set -euo pipefail
mkdir -p "$REMOTE_ROOT/logs"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

tmux new-session -d -s "$SESSION" "docker run --rm \\
    --name $CONTAINER \\
    --gpus all \\
    --shm-size 8g \\
    -e TRAIN_CORPUS='$TRAIN_CORPUS' \\
    -e EVAL_CORPUS='$EVAL_CORPUS' \\
    -e TRAIN_BASELINE='$TRAIN_BASELINE' \\
    -e EVAL_BASELINE='$EVAL_BASELINE' \\
    -e TRAIN_BM25_CACHE='$TRAIN_BM25_CACHE' \\
    -e EVAL_BM25_CACHE='$EVAL_BM25_CACHE' \\
    -e STAGE_B_DIR='$STAGE_B_DIR' \\
    -e STAGE_B_EVAL='$STAGE_B_EVAL' \\
    -e STAGE_B_TRAIN_FULL='$STAGE_B_TRAIN_FULL' \\
    -e STAGE_C_TRAIN='$STAGE_C_TRAIN' \\
    -e STAGE_C_EVAL_ROWS='$STAGE_C_EVAL_ROWS' \\
    -e STAGE_C_DIR='$STAGE_C_DIR' \\
    -e STAGE_C_EVAL='$STAGE_C_EVAL' \\
    -e STAGE_C_DOC_ACTIVE_K='$STAGE_C_DOC_ACTIVE_K' \\
    -e STAGE_C_QUERY_ACTIVE_K='$STAGE_C_QUERY_ACTIVE_K' \\
    -v $REPO_DIR:/workspace \\
    -v $DIFFSAE_DIR:/diffsae-codex \\
    -v $REMOTE_ROOT:$REMOTE_ROOT \\
    -v $REMOTE_ROOT/clearml_env.sh:/clearml_env.sh:ro \\
    -w /workspace \\
    $IMAGE \\
    bash -lc '
set -euo pipefail
source /clearml_env.sh || true
python3 -m pip install --quiet --user clearml
export PATH=\"\\\$HOME/.local/bin:\\\$PATH\"
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

read STAGE_B_SAE_WEIGHT STAGE_B_BM25_WEIGHT < <(python3 scripts/research_sae_checkpoint_scales.py \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\")
python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"\\\$TRAIN_CORPUS\" \\
    --checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"\\\$STAGE_B_TRAIN_FULL\" \\
    --write-rankings \\
    --bm25-cache \"\\\$TRAIN_BM25_CACHE\" \\
    --bm25-rankings-cache \"\\\$TRAIN_BASELINE/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight \"\\\$STAGE_B_SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$STAGE_B_BM25_WEIGHT\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
    --embedding-root \"\\\$TRAIN_CORPUS\" \\
    --rankings \"\\\$STAGE_B_TRAIN_FULL/m110_full_corpus_rankings.jsonl\" \\
    --output-root \"\\\$STAGE_C_TRAIN\" \\
    --candidate-k 120 \\
    --source-top-k 200 \\
    --split train \\
    --source-family bm25sae_stagec_actual_train_misses \\
    --teacher-fusion-rank-weight 0.5 \\
    --teacher-bm25-rank-weight 0.1

python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
    --embedding-root \"\\\$EVAL_CORPUS\" \\
    --rankings \"\\\$STAGE_B_EVAL/m110_full_corpus_rankings.jsonl\" \\
    --output-root \"\\\$STAGE_C_EVAL_ROWS\" \\
    --candidate-k 120 \\
    --source-top-k 200 \\
    --split validation \\
    --source-family bm25sae_stagec_actual_eval_misses \\
    --teacher-fusion-rank-weight 0.5 \\
    --teacher-bm25-rank-weight 0.1

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \\
    --train-root \"\\\$STAGE_C_TRAIN\" \\
    --eval-root \"\\\$STAGE_C_EVAL_ROWS\" \\
    --output-dir \"\\\$STAGE_C_DIR\" \\
    --init-checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
    --run-name bm25sae-pplx16384k96-stagec-v1 \\
    --candidate-k 120 \\
    --n-features 16384 \\
    --feature-k 96 \\
    --steps 5000 \\
    --st-after 3500 \\
    --batch-size 12 \\
    --loss-teacher-kl 0.35 \\
    --loss-complement 0.5 \\
    --eval-every 250 \\
    --device cuda \\
    --clearml-project psql_bm25s_sae/M130 \\
    --clearml-task-name bm25sae-pplx16384k96-stagec-v1

read STAGE_C_SAE_WEIGHT STAGE_C_BM25_WEIGHT < <(python3 scripts/research_sae_checkpoint_scales.py \"\\\$STAGE_C_DIR/bm25sae_stageb_best.pt\")
python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"\\\$EVAL_CORPUS\" \\
    --checkpoint \"\\\$STAGE_C_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"\\\$STAGE_C_EVAL\" \\
    --write-rankings \\
    --bm25-cache \"\\\$EVAL_BM25_CACHE\" \\
    --bm25-rankings-cache \"\\\$EVAL_BASELINE/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight \"\\\$STAGE_C_SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$STAGE_C_BM25_WEIGHT\" \\
    --doc-active-k \"\\\$STAGE_C_DOC_ACTIVE_K\" \\
    --query-active-k \"\\\$STAGE_C_QUERY_ACTIVE_K\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m130_miss_taxonomy.py \\
    --rankings \"\\\$STAGE_C_EVAL/m110_full_corpus_rankings.jsonl\" \\
    --output \"\\\$STAGE_C_EVAL/bm25sae_miss_taxonomy.json\"
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG"
REMOTE
