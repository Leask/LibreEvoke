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

STAGE_B_RUN="${STAGE_B_RUN:-bm25sae-m150-pplx16384k96-stageb-from-best-v1}"
STAGE_C_RUN="${STAGE_C_RUN:-bm25sae-m150-pplx16384k96-stagec-c0-v1}"
SESSION="${SESSION:-bm25sae_m150_stagec_c0_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

TRAIN_CORPUS="${TRAIN_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-corpus}"
EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
TRAIN_BASELINE="${TRAIN_BASELINE:-$RUNS_ROOT/m130-pplx-all-data-dense-baseline}"
EVAL_BASELINE="${EVAL_BASELINE:-$RUNS_ROOT/${STAGE_B_RUN}-dense-baseline}"
TRAIN_BM25_CACHE="${TRAIN_BM25_CACHE:-$TRAIN_CORPUS/bm25_index_cache.pkl}"
EVAL_BM25_CACHE="${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"

STAGE_B_DIR="${STAGE_B_DIR:-$RUNS_ROOT/$STAGE_B_RUN}"
STAGE_B_TRAIN_FULL="${STAGE_B_TRAIN_FULL:-$RUNS_ROOT/$STAGE_C_RUN-stageb-train-full-corpus}"
STAGE_B_EVAL_FOR_ROWS="${STAGE_B_EVAL_FOR_ROWS:-$RUNS_ROOT/$STAGE_C_RUN-stageb-eval-for-rows}"

STAGE_C_TRAIN="${STAGE_C_TRAIN:-$RUNS_ROOT/$STAGE_C_RUN-candidate-rows}"
STAGE_C_EVAL_ROWS="${STAGE_C_EVAL_ROWS:-$RUNS_ROOT/$STAGE_C_RUN-eval-candidate-rows}"
STAGE_C_DIR="${STAGE_C_DIR:-$RUNS_ROOT/$STAGE_C_RUN}"
STAGE_C_EVAL="${STAGE_C_EVAL:-$RUNS_ROOT/$STAGE_C_RUN-full-corpus-eval}"

STAGE_C_STEPS="${STAGE_C_STEPS:-5000}"
STAGE_C_BATCH_SIZE="${STAGE_C_BATCH_SIZE:-12}"
STAGE_C_TRAIN_EXTRA_ARGS="${STAGE_C_TRAIN_EXTRA_ARGS:-}"
STAGE_C_CANDIDATE_K="${STAGE_C_CANDIDATE_K:-120}"
STAGE_C_SOURCE_TOP_K="${STAGE_C_SOURCE_TOP_K:-200}"
STAGE_C_DOC_ACTIVE_K="${STAGE_C_DOC_ACTIVE_K:-64}"
STAGE_C_QUERY_ACTIVE_K="${STAGE_C_QUERY_ACTIVE_K:-80}"
STAGE_C_EVAL_MAX_DF_RATIO="${STAGE_C_EVAL_MAX_DF_RATIO:-0}"
STAGE_C_TEACHER_DENSE_WEIGHT="${STAGE_C_TEACHER_DENSE_WEIGHT:-0.4}"
STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT:-0.2}"
STAGE_C_TEACHER_BM25_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_RANK_WEIGHT:-0.1}"
STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT:-0.8}"
STAGE_C_TEACHER_SAE_RANK_WEIGHT="${STAGE_C_TEACHER_SAE_RANK_WEIGHT:-0.2}"
STAGE_C_KEEP_HARD_NEGATIVE_ORDER="${STAGE_C_KEEP_HARD_NEGATIVE_ORDER:-0}"
STAGE_C_ROW_WEIGHT_DEFAULT="${STAGE_C_ROW_WEIGHT_DEFAULT:-1.0}"
STAGE_C_ROW_WEIGHT_BM25_SAE_HIT="${STAGE_C_ROW_WEIGHT_BM25_SAE_HIT:-1.0}"
STAGE_C_ROW_WEIGHT_DENSE_MISS="${STAGE_C_ROW_WEIGHT_DENSE_MISS:-1.0}"
STAGE_C_ROW_WEIGHT_SCORE_LOW="${STAGE_C_ROW_WEIGHT_SCORE_LOW:-1.0}"
STAGE_C_ROW_WEIGHT_NOT_RETRIEVED="${STAGE_C_ROW_WEIGHT_NOT_RETRIEVED:-1.0}"

# These active-k values control the rankings used to build Stage-C rows.
# Keep them at 0 for original Stage-C shape, or set doc64/query80 for a
# deployment-shaped hard-negative refresh.
STAGE_B_RANKING_DOC_ACTIVE_K="${STAGE_B_RANKING_DOC_ACTIVE_K:-0}"
STAGE_B_RANKING_QUERY_ACTIVE_K="${STAGE_B_RANKING_QUERY_ACTIVE_K:-0}"
STAGE_B_RANKING_MAX_DF_RATIO="${STAGE_B_RANKING_MAX_DF_RATIO:-0}"

# Optional manual weights let us build candidate rows from the same fusion
# geometry used by the full-corpus evaluator. If unset, weights are read from
# the Stage-B checkpoint.
STAGE_B_SAE_WEIGHT="${STAGE_B_SAE_WEIGHT:-}"
STAGE_B_BM25_WEIGHT="${STAGE_B_BM25_WEIGHT:-}"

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
    -e STAGE_B_TRAIN_FULL='$STAGE_B_TRAIN_FULL' \\
    -e STAGE_B_EVAL_FOR_ROWS='$STAGE_B_EVAL_FOR_ROWS' \\
    -e STAGE_C_TRAIN='$STAGE_C_TRAIN' \\
    -e STAGE_C_EVAL_ROWS='$STAGE_C_EVAL_ROWS' \\
    -e STAGE_C_DIR='$STAGE_C_DIR' \\
    -e STAGE_C_EVAL='$STAGE_C_EVAL' \\
    -e STAGE_C_RUN='$STAGE_C_RUN' \\
    -e STAGE_C_STEPS='$STAGE_C_STEPS' \\
    -e STAGE_C_BATCH_SIZE='$STAGE_C_BATCH_SIZE' \\
    -e STAGE_C_TRAIN_EXTRA_ARGS='$STAGE_C_TRAIN_EXTRA_ARGS' \\
    -e STAGE_C_CANDIDATE_K='$STAGE_C_CANDIDATE_K' \\
    -e STAGE_C_SOURCE_TOP_K='$STAGE_C_SOURCE_TOP_K' \\
    -e STAGE_C_DOC_ACTIVE_K='$STAGE_C_DOC_ACTIVE_K' \\
    -e STAGE_C_QUERY_ACTIVE_K='$STAGE_C_QUERY_ACTIVE_K' \\
    -e STAGE_C_EVAL_MAX_DF_RATIO='$STAGE_C_EVAL_MAX_DF_RATIO' \\
    -e STAGE_C_TEACHER_DENSE_WEIGHT='$STAGE_C_TEACHER_DENSE_WEIGHT' \\
    -e STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT='$STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT' \\
    -e STAGE_C_TEACHER_BM25_RANK_WEIGHT='$STAGE_C_TEACHER_BM25_RANK_WEIGHT' \\
    -e STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT='$STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT' \\
    -e STAGE_C_TEACHER_SAE_RANK_WEIGHT='$STAGE_C_TEACHER_SAE_RANK_WEIGHT' \\
    -e STAGE_C_KEEP_HARD_NEGATIVE_ORDER='$STAGE_C_KEEP_HARD_NEGATIVE_ORDER' \\
    -e STAGE_C_ROW_WEIGHT_DEFAULT='$STAGE_C_ROW_WEIGHT_DEFAULT' \\
    -e STAGE_C_ROW_WEIGHT_BM25_SAE_HIT='$STAGE_C_ROW_WEIGHT_BM25_SAE_HIT' \\
    -e STAGE_C_ROW_WEIGHT_DENSE_MISS='$STAGE_C_ROW_WEIGHT_DENSE_MISS' \\
    -e STAGE_C_ROW_WEIGHT_SCORE_LOW='$STAGE_C_ROW_WEIGHT_SCORE_LOW' \\
    -e STAGE_C_ROW_WEIGHT_NOT_RETRIEVED='$STAGE_C_ROW_WEIGHT_NOT_RETRIEVED' \\
    -e STAGE_B_RANKING_DOC_ACTIVE_K='$STAGE_B_RANKING_DOC_ACTIVE_K' \\
    -e STAGE_B_RANKING_QUERY_ACTIVE_K='$STAGE_B_RANKING_QUERY_ACTIVE_K' \\
    -e STAGE_B_RANKING_MAX_DF_RATIO='$STAGE_B_RANKING_MAX_DF_RATIO' \\
    -e STAGE_B_SAE_WEIGHT='$STAGE_B_SAE_WEIGHT' \\
    -e STAGE_B_BM25_WEIGHT='$STAGE_B_BM25_WEIGHT' \\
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

if [ -z \"\\\$STAGE_B_SAE_WEIGHT\" ] || [ -z \"\\\$STAGE_B_BM25_WEIGHT\" ]; then
    read STAGE_B_SAE_WEIGHT STAGE_B_BM25_WEIGHT < <(
        python3 scripts/research_sae_checkpoint_scales.py \\
            \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\"
    )
fi
echo \"Stage-B fusion weights: SAE=\\\$STAGE_B_SAE_WEIGHT BM25=\\\$STAGE_B_BM25_WEIGHT\"

python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"\\\$TRAIN_CORPUS\" \\
    --checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"\\\$STAGE_B_TRAIN_FULL\" \\
    --write-rankings \\
    --bm25-cache \"\\\$TRAIN_BM25_CACHE\" \\
    --bm25-rankings-cache \"\\\$TRAIN_BASELINE/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight \"\\\$STAGE_B_SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$STAGE_B_BM25_WEIGHT\" \\
    --doc-active-k \"\\\$STAGE_B_RANKING_DOC_ACTIVE_K\" \\
    --query-active-k \"\\\$STAGE_B_RANKING_QUERY_ACTIVE_K\" \\
    --max-df-ratio \"\\\$STAGE_B_RANKING_MAX_DF_RATIO\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"\\\$EVAL_CORPUS\" \\
    --checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
    --output-dir \"\\\$STAGE_B_EVAL_FOR_ROWS\" \\
    --write-rankings \\
    --bm25-cache \"\\\$EVAL_BM25_CACHE\" \\
    --bm25-rankings-cache \"\\\$EVAL_BASELINE/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight \"\\\$STAGE_B_SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$STAGE_B_BM25_WEIGHT\" \\
    --doc-active-k \"\\\$STAGE_B_RANKING_DOC_ACTIVE_K\" \\
    --query-active-k \"\\\$STAGE_B_RANKING_QUERY_ACTIVE_K\" \\
    --max-df-ratio \"\\\$STAGE_B_RANKING_MAX_DF_RATIO\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

CANDIDATE_ROW_EXTRA_ARGS=()
if [ \"\\\$STAGE_C_KEEP_HARD_NEGATIVE_ORDER\" = \"1\" ]; then
    CANDIDATE_ROW_EXTRA_ARGS+=(--keep-hard-negative-order)
fi

python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
    --embedding-root \"\\\$TRAIN_CORPUS\" \\
    --rankings \"\\\$STAGE_B_TRAIN_FULL/m110_full_corpus_rankings.jsonl\" \\
    --output-root \"\\\$STAGE_C_TRAIN\" \\
    --candidate-k \"\\\$STAGE_C_CANDIDATE_K\" \\
    --source-top-k \"\\\$STAGE_C_SOURCE_TOP_K\" \\
    --split train \\
    --source-family \"\\\$STAGE_C_RUN\" \\
    --teacher-dense-weight \"\\\$STAGE_C_TEACHER_DENSE_WEIGHT\" \\
    --teacher-fusion-rank-weight \"\\\$STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT\" \\
    --teacher-bm25-rank-weight \"\\\$STAGE_C_TEACHER_BM25_RANK_WEIGHT\" \\
    --teacher-bm25-sae-rank-weight \"\\\$STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT\" \\
    --teacher-sae-rank-weight \"\\\$STAGE_C_TEACHER_SAE_RANK_WEIGHT\" \\
    --row-weight-default \"\\\$STAGE_C_ROW_WEIGHT_DEFAULT\" \\
    --row-weight-bm25-sae-hit \"\\\$STAGE_C_ROW_WEIGHT_BM25_SAE_HIT\" \\
    --row-weight-dense-miss \"\\\$STAGE_C_ROW_WEIGHT_DENSE_MISS\" \\
    --row-weight-score-low \"\\\$STAGE_C_ROW_WEIGHT_SCORE_LOW\" \\
    --row-weight-not-retrieved \"\\\$STAGE_C_ROW_WEIGHT_NOT_RETRIEVED\" \\
    \"\\\${CANDIDATE_ROW_EXTRA_ARGS[@]}\"

python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
    --embedding-root \"\\\$EVAL_CORPUS\" \\
    --rankings \"\\\$STAGE_B_EVAL_FOR_ROWS/m110_full_corpus_rankings.jsonl\" \\
    --output-root \"\\\$STAGE_C_EVAL_ROWS\" \\
    --candidate-k \"\\\$STAGE_C_CANDIDATE_K\" \\
    --source-top-k \"\\\$STAGE_C_SOURCE_TOP_K\" \\
    --split validation \\
    --source-family \"\\\$STAGE_C_RUN\" \\
    --teacher-dense-weight \"\\\$STAGE_C_TEACHER_DENSE_WEIGHT\" \\
    --teacher-fusion-rank-weight \"\\\$STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT\" \\
    --teacher-bm25-rank-weight \"\\\$STAGE_C_TEACHER_BM25_RANK_WEIGHT\" \\
    --teacher-bm25-sae-rank-weight \"\\\$STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT\" \\
    --teacher-sae-rank-weight \"\\\$STAGE_C_TEACHER_SAE_RANK_WEIGHT\" \\
    --row-weight-default \"\\\$STAGE_C_ROW_WEIGHT_DEFAULT\" \\
    --row-weight-bm25-sae-hit \"\\\$STAGE_C_ROW_WEIGHT_BM25_SAE_HIT\" \\
    --row-weight-dense-miss \"\\\$STAGE_C_ROW_WEIGHT_DENSE_MISS\" \\
    --row-weight-score-low \"\\\$STAGE_C_ROW_WEIGHT_SCORE_LOW\" \\
    --row-weight-not-retrieved \"\\\$STAGE_C_ROW_WEIGHT_NOT_RETRIEVED\" \\
    \"\\\${CANDIDATE_ROW_EXTRA_ARGS[@]}\"

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \\
    --train-root \"\\\$STAGE_C_TRAIN\" \\
    --eval-root \"\\\$STAGE_C_EVAL_ROWS\" \\
    --output-dir \"\\\$STAGE_C_DIR\" \\
    --init-checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
    --run-name \"\\\$STAGE_C_RUN\" \\
    --candidate-k \"\\\$STAGE_C_CANDIDATE_K\" \\
    --n-features 16384 \\
    --feature-k 96 \\
    --steps \"\\\$STAGE_C_STEPS\" \\
    --st-after 3500 \\
    --batch-size \"\\\$STAGE_C_BATCH_SIZE\" \\
    --loss-teacher-kl 0.35 \\
    --loss-complement 0.5 \\
    --eval-every 250 \\
    --device cuda \\
    --clearml-project psql_bm25s_sae/M150 \\
    --clearml-task-name \"\\\$STAGE_C_RUN\" \\
    \\\$STAGE_C_TRAIN_EXTRA_ARGS

read STAGE_C_SAE_WEIGHT STAGE_C_BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \\
        \"\\\$STAGE_C_DIR/bm25sae_stageb_best.pt\"
)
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
    --max-df-ratio \"\\\$STAGE_C_EVAL_MAX_DF_RATIO\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m130_miss_taxonomy.py \\
    --rankings \"\\\$STAGE_C_EVAL/m110_full_corpus_rankings.jsonl\" \\
    --output \"\\\$STAGE_C_EVAL/bm25sae_miss_taxonomy.json\"
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG"
REMOTE
