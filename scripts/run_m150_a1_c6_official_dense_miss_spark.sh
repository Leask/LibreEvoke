#!/usr/bin/env bash

set -euo pipefail

# C6 builds Stage-C rows from official non-test BEIR qrels instead of the
# broad M130 continuity surface. This directly fixes the C5 failure mode:
# dense-miss rows were too rare to move the model.

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/ii42_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
DATA_ROOT="${DATA_ROOT:-$REMOTE_ROOT/data}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

STAGE_B_RUN="${STAGE_B_RUN:-bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1}"
STAGE_C_RUN="${STAGE_C_RUN:-bm25sae-m150-a1-c6-official-dense-miss-v1}"
SESSION="${SESSION:-bm25sae_m150_a1_c6_official_dense_miss_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
EVAL_BASELINE="${EVAL_BASELINE:-$RUNS_ROOT/${STAGE_B_RUN}-dense-baseline}"
EVAL_BM25_CACHE="${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"

STAGE_B_DIR="${STAGE_B_DIR:-$RUNS_ROOT/$STAGE_B_RUN}"
SURFACE_ROOT="${SURFACE_ROOT:-$RUNS_ROOT/$STAGE_C_RUN-official-surfaces}"
STAGE_C_TRAIN="${STAGE_C_TRAIN:-$RUNS_ROOT/$STAGE_C_RUN-candidate-rows}"
STAGE_C_EVAL_ROWS="${STAGE_C_EVAL_ROWS:-$RUNS_ROOT/$STAGE_C_RUN-eval-candidate-rows}"
STAGE_C_DIR="${STAGE_C_DIR:-$RUNS_ROOT/$STAGE_C_RUN}"
STAGE_C_EVAL="${STAGE_C_EVAL:-$RUNS_ROOT/$STAGE_C_RUN-full-corpus-eval}"

TRAIN_SPECS="${TRAIN_SPECS:-fiqa:train,nfcorpus:train,scifact:train}"
EVAL_SPECS="${EVAL_SPECS:-fiqa:dev,nfcorpus:dev,quora:dev}"

STAGE_C_STEPS="${STAGE_C_STEPS:-9000}"
STAGE_C_BATCH_SIZE="${STAGE_C_BATCH_SIZE:-10}"
STAGE_C_CANDIDATE_K="${STAGE_C_CANDIDATE_K:-160}"
STAGE_C_SOURCE_TOP_K="${STAGE_C_SOURCE_TOP_K:-300}"
STAGE_C_DOC_ACTIVE_K="${STAGE_C_DOC_ACTIVE_K:-96}"
STAGE_C_QUERY_ACTIVE_K="${STAGE_C_QUERY_ACTIVE_K:-96}"
STAGE_C_MAX_DF_RATIO="${STAGE_C_MAX_DF_RATIO:-0.12}"

STAGE_C_TEACHER_DENSE_WEIGHT="${STAGE_C_TEACHER_DENSE_WEIGHT:-0.80}"
STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT:-0.75}"
STAGE_C_TEACHER_BM25_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_RANK_WEIGHT:-0.05}"
STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT="${STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT:-0.15}"
STAGE_C_TEACHER_SAE_RANK_WEIGHT="${STAGE_C_TEACHER_SAE_RANK_WEIGHT:-0.10}"

STAGE_C_ROW_WEIGHT_DEFAULT="${STAGE_C_ROW_WEIGHT_DEFAULT:-1.0}"
STAGE_C_ROW_WEIGHT_BM25_SAE_HIT="${STAGE_C_ROW_WEIGHT_BM25_SAE_HIT:-0.45}"
STAGE_C_ROW_WEIGHT_DENSE_MISS="${STAGE_C_ROW_WEIGHT_DENSE_MISS:-4.0}"
STAGE_C_ROW_WEIGHT_SCORE_LOW="${STAGE_C_ROW_WEIGHT_SCORE_LOW:-2.5}"
STAGE_C_ROW_WEIGHT_NOT_RETRIEVED="${STAGE_C_ROW_WEIGHT_NOT_RETRIEVED:-1.5}"

STAGE_C_TRAIN_EXTRA_ARGS="${STAGE_C_TRAIN_EXTRA_ARGS:-\
--fusion-normalize-sae \
--weighted-row-sampling \
--loss-recall 1.35 \
--loss-multi-ce 1.0 \
--loss-teacher-kl 0.65 \
--loss-complement 0.75 \
--loss-scale-regularization 0.01 \
--target-sae-scale 1.0 \
--target-bm25-scale 0.45 \
--selection-hit-k 20 \
--selection-hit-weight 1.3 \
--selection-mrr-weight 0.8 \
--selection-scale-drift-weight 0.05}"
STAGE_C_CLEARML_PROJECT="${STAGE_C_CLEARML_PROJECT:-ii42_sae/M150}"
STAGE_C_CLEARML_TASK_NAME="${STAGE_C_CLEARML_TASK_NAME:-$STAGE_C_RUN}"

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
    -e BEIR_ROOT='$BEIR_ROOT' \\
    -e MATERIALIZED_ROOT='$MATERIALIZED_ROOT' \\
    -e EVAL_CORPUS='$EVAL_CORPUS' \\
    -e EVAL_BASELINE='$EVAL_BASELINE' \\
    -e EVAL_BM25_CACHE='$EVAL_BM25_CACHE' \\
    -e STAGE_B_DIR='$STAGE_B_DIR' \\
    -e SURFACE_ROOT='$SURFACE_ROOT' \\
    -e STAGE_C_TRAIN='$STAGE_C_TRAIN' \\
    -e STAGE_C_EVAL_ROWS='$STAGE_C_EVAL_ROWS' \\
    -e STAGE_C_DIR='$STAGE_C_DIR' \\
    -e STAGE_C_EVAL='$STAGE_C_EVAL' \\
    -e STAGE_C_RUN='$STAGE_C_RUN' \\
    -e TRAIN_SPECS='$TRAIN_SPECS' \\
    -e EVAL_SPECS='$EVAL_SPECS' \\
    -e STAGE_C_STEPS='$STAGE_C_STEPS' \\
    -e STAGE_C_BATCH_SIZE='$STAGE_C_BATCH_SIZE' \\
    -e STAGE_C_CANDIDATE_K='$STAGE_C_CANDIDATE_K' \\
    -e STAGE_C_SOURCE_TOP_K='$STAGE_C_SOURCE_TOP_K' \\
    -e STAGE_C_DOC_ACTIVE_K='$STAGE_C_DOC_ACTIVE_K' \\
    -e STAGE_C_QUERY_ACTIVE_K='$STAGE_C_QUERY_ACTIVE_K' \\
    -e STAGE_C_MAX_DF_RATIO='$STAGE_C_MAX_DF_RATIO' \\
    -e STAGE_C_TEACHER_DENSE_WEIGHT='$STAGE_C_TEACHER_DENSE_WEIGHT' \\
    -e STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT='$STAGE_C_TEACHER_BM25_DENSE_RANK_WEIGHT' \\
    -e STAGE_C_TEACHER_BM25_RANK_WEIGHT='$STAGE_C_TEACHER_BM25_RANK_WEIGHT' \\
    -e STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT='$STAGE_C_TEACHER_BM25_SAE_RANK_WEIGHT' \\
    -e STAGE_C_TEACHER_SAE_RANK_WEIGHT='$STAGE_C_TEACHER_SAE_RANK_WEIGHT' \\
    -e STAGE_C_ROW_WEIGHT_DEFAULT='$STAGE_C_ROW_WEIGHT_DEFAULT' \\
    -e STAGE_C_ROW_WEIGHT_BM25_SAE_HIT='$STAGE_C_ROW_WEIGHT_BM25_SAE_HIT' \\
    -e STAGE_C_ROW_WEIGHT_DENSE_MISS='$STAGE_C_ROW_WEIGHT_DENSE_MISS' \\
    -e STAGE_C_ROW_WEIGHT_SCORE_LOW='$STAGE_C_ROW_WEIGHT_SCORE_LOW' \\
    -e STAGE_C_ROW_WEIGHT_NOT_RETRIEVED='$STAGE_C_ROW_WEIGHT_NOT_RETRIEVED' \\
    -e STAGE_C_TRAIN_EXTRA_ARGS='$STAGE_C_TRAIN_EXTRA_ARGS' \\
    -e STAGE_C_CLEARML_PROJECT='$STAGE_C_CLEARML_PROJECT' \\
    -e STAGE_C_CLEARML_TASK_NAME='$STAGE_C_CLEARML_TASK_NAME' \\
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

read STAGE_B_SAE_WEIGHT STAGE_B_BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \\
        \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\"
)
echo \"Stage-B fusion weights: SAE=\\\$STAGE_B_SAE_WEIGHT BM25=\\\$STAGE_B_BM25_WEIGHT\"

build_rows_for_specs() {
    local specs=\"\\\$1\"
    local split_name=\"\\\$2\"
    local merged_root=\"\\\$3\"
    local input_args=()
    IFS=\",\" read -ra items <<< \"\\\$specs\"
    for item in \"\\\${items[@]}\"; do
        local dataset=\"\\\${item%%:*}\"
        local qrel_split=\"\\\${item#*:}\"
        local safe=\"\\\${dataset}_\\\${qrel_split//+/_}\"
        local surface=\"\\\$SURFACE_ROOT/\\\$split_name/\\\$safe\"
        local ranking_dir=\"\\\$surface/stageb-rankings\"
        local rows_dir=\"\\\$surface/candidate-rows\"
        echo \"building \\\$split_name rows for \\\$dataset \\\$qrel_split\"
        rm -rf \"\\\$surface\"
        mkdir -p \"\\\$surface\"
        python3 scripts/research_sae_prepare_beir_qrels_surface.py \\
            --beir-root \"\\\$BEIR_ROOT\" \\
            --materialized-root \"\\\$MATERIALIZED_ROOT\" \\
            --dataset \"\\\$dataset\" \\
            --qrel-split \"\\\$qrel_split\" \\
            --output-root \"\\\$surface\"
        python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
            --corpus-root \"\\\$surface\" \\
            --checkpoint \"\\\$STAGE_B_DIR/bm25sae_stageb_best.pt\" \\
            --output-dir \"\\\$ranking_dir\" \\
            --write-rankings \\
            --bm25-cache \"\\\$MATERIALIZED_ROOT/\\\$dataset/bm25_index_cache.pkl\" \\
            --score-fusion-sae-weight \"\\\$STAGE_B_SAE_WEIGHT\" \\
            --score-fusion-bm25-weight \"\\\$STAGE_B_BM25_WEIGHT\" \\
            --doc-active-k \"\\\$STAGE_C_DOC_ACTIVE_K\" \\
            --query-active-k \"\\\$STAGE_C_QUERY_ACTIVE_K\" \\
            --max-df-ratio \"\\\$STAGE_C_MAX_DF_RATIO\" \\
            --query-batch-size 64 \\
            --doc-batch-size 2048 \\
            --device cuda
        python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
            --embedding-root \"\\\$surface\" \\
            --rankings \"\\\$ranking_dir/m110_full_corpus_rankings.jsonl\" \\
            --output-root \"\\\$rows_dir\" \\
            --candidate-k \"\\\$STAGE_C_CANDIDATE_K\" \\
            --source-top-k \"\\\$STAGE_C_SOURCE_TOP_K\" \\
            --split \"\\\$split_name\" \\
            --source-family \"\\\$STAGE_C_RUN:\\\$dataset:\\\$qrel_split\" \\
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
            --keep-hard-negative-order
        input_args+=(--input-root \"\\\$rows_dir\")
    done
    rm -rf \"\\\$merged_root\"
    python3 scripts/research_sae_merge_candidate_rows.py \\
        \"\\\${input_args[@]}\" \\
        --output-root \"\\\$merged_root\" \\
        --corpus-root \"\\\$SURFACE_ROOT/unused-corpus-root\" \\
        --source-prefix \"\\\$STAGE_C_RUN:\\\$split_name\" \\
        --split \"\\\$split_name\" \\
        --write-filtered-corpus
}

build_rows_for_specs \"\\\$TRAIN_SPECS\" train \"\\\$STAGE_C_TRAIN\"
build_rows_for_specs \"\\\$EVAL_SPECS\" validation \"\\\$STAGE_C_EVAL_ROWS\"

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
    --st-after 5500 \\
    --batch-size \"\\\$STAGE_C_BATCH_SIZE\" \\
    --eval-every 250 \\
    --device cuda \\
    --clearml-project \"\\\$STAGE_C_CLEARML_PROJECT\" \\
    --clearml-task-name \"\\\$STAGE_C_CLEARML_TASK_NAME\" \\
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
    --max-df-ratio \"\\\$STAGE_C_MAX_DF_RATIO\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m130_miss_taxonomy.py \\
    --rankings \"\\\$STAGE_C_EVAL/m110_full_corpus_rankings.jsonl\" \\
    --output \"\\\$STAGE_C_EVAL/bm25sae_miss_taxonomy.json\"
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG"
REMOTE
