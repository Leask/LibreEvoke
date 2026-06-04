#!/usr/bin/env bash

set -euo pipefail

# M152 rebuilds Stage B around the actual target: full-corpus BM25+SAE
# admission/ranking. It starts from M150 Stage A, uses full document corpora,
# and caps only train/eval query counts for the first B0 canary.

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

RUN_NAME="${RUN_NAME:-bm25sae-m152-broad-supervised-stageb-b0-lite-v1}"
SESSION="${SESSION:-bm25sae_m152_broad_supervised_stageb_b0_lite_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"
CLEARML_PROJECT="${CLEARML_PROJECT:-ii42_sae/M152}"
CLEARML_TASK_NAME="${CLEARML_TASK_NAME:-$RUN_NAME}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
STAGE_A_RUN="${STAGE_A_RUN:-bm25sae-m150-pplx16384k96-stagea-v1}"
STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_best.pt}"
SURFACE_ROOT="${SURFACE_ROOT:-$RUNS_ROOT/$RUN_NAME-surfaces}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"

CONTINUITY_EVAL_CORPUS="${CONTINUITY_EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
CONTINUITY_EVAL_BASELINE="${CONTINUITY_EVAL_BASELINE:-$RUNS_ROOT/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-dense-baseline}"
CONTINUITY_BM25_CACHE="${CONTINUITY_BM25_CACHE:-$CONTINUITY_EVAL_CORPUS/bm25_index_cache.pkl}"
FULL_EVAL_DIR="${FULL_EVAL_DIR:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval}"
REUSE_EXISTING_ROWS="${REUSE_EXISTING_ROWS:-0}"

TRAIN_SPECS="${TRAIN_SPECS:-fiqa:train:0,nfcorpus:train:0,scifact:train:0,quora:dev:5000}"
EVAL_SPECS="${EVAL_SPECS:-fiqa:dev:0,nfcorpus:dev:0}"

STEPS="${STEPS:-4000}"
BATCH_SIZE="${BATCH_SIZE:-6}"
LR="${LR:-3.0e-5}"
ST_AFTER="${ST_AFTER:-2600}"
CANDIDATE_K="${CANDIDATE_K:-192}"
SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
FEATURE_K="${FEATURE_K:-128}"
RETRIEVAL_K="${RETRIEVAL_K:-100}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"

ssh "$SPARK_HOST" bash -s <<REMOTE
set -euo pipefail

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME"
if [ ! -f "$STAGE_A_CKPT" ]; then
    echo "missing Stage A checkpoint: $STAGE_A_CKPT" >&2
    exit 1
fi
if [ ! -f "$CLEARML_ENV" ]; then
    echo "missing ClearML env file: $CLEARML_ENV" >&2
    exit 1
fi

tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
for path in "$TRAIN_ROWS" "$EVAL_ROWS" "$OUTPUT_DIR" "$FULL_EVAL_DIR"; do
    if [ "$REUSE_EXISTING_ROWS" = "1" ] \
        && { [ "\$path" = "$TRAIN_ROWS" ] || [ "\$path" = "$EVAL_ROWS" ]; }; then
        continue
    fi
    if [ -d "\$path" ]; then
        mv "\$path" "\$path.backup.\$(date +%Y%m%d-%H%M%S)"
    fi
done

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
    -v $REMOTE_ROOT:$REMOTE_ROOT \\
    -w /workspace \\
    $IMAGE \\
    bash -lc '
set -euo pipefail
source /clearml_env.sh || true
export CLEARML_CONFIG_FILE=/container-home/clearml.conf
python3 -m pip install --quiet --user clearml
export PATH=\"\\\$HOME/.local/bin:\\\$PATH\"
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

build_rows_for_specs() {
    local specs=\"\\\$1\"
    local split_name=\"\\\$2\"
    local merged_root=\"\\\$3\"
    local input_args=()
    IFS=\",\" read -ra items <<< \"\\\$specs\"
    for item in \"\\\${items[@]}\"; do
        IFS=\":\" read -r dataset qrel_splits max_queries <<< \"\\\$item\"
        local safe=\"\\\${dataset}_\\\${qrel_splits//+/_}_max\\\${max_queries}\"
        local surface=\"'$SURFACE_ROOT'/\\\$split_name/\\\$safe\"
        local ranking_dir=\"\\\$surface/stagea-rankings\"
        local rows_dir=\"\\\$surface/candidate-rows\"
        local qrel_args=()
        IFS=\"+\" read -ra qrels <<< \"\\\$qrel_splits\"
        for qrel in \"\\\${qrels[@]}\"; do
            qrel_args+=(--qrel-split \"\\\$qrel\")
        done
        local max_args=()
        if [ \"\\\${max_queries:-0}\" != \"0\" ]; then
            max_args+=(--max-queries \"\\\$max_queries\")
        fi

        if [ -f \"\\\$rows_dir/m130_candidate_rows_summary.json\" ] \\
            && [ -f \"\\\$ranking_dir/m110_full_corpus_rankings.jsonl\" ]; then
            echo \"[m152] reusing \\\$split_name surface: \\\$dataset \\\$qrel_splits max=\\\${max_queries:-0}\"
            input_args+=(--input-root \"\\\$rows_dir\")
            continue
        fi

        echo \"[m152] building \\\$split_name surface: \\\$dataset \\\$qrel_splits max=\\\${max_queries:-0}\"
        rm -rf \"\\\$surface\"
        mkdir -p \"\\\$surface\"
        python3 scripts/research_sae_prepare_beir_qrels_surface.py \\
            --beir-root \"'$BEIR_ROOT'\" \\
            --materialized-root \"'$MATERIALIZED_ROOT'\" \\
            --dataset \"\\\$dataset\" \\
            --output-root \"\\\$surface\" \\
            \"\\\${qrel_args[@]}\" \\
            \"\\\${max_args[@]}\"

        python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
            --corpus-root \"\\\$surface\" \\
            --checkpoint \"'$STAGE_A_CKPT'\" \\
            --output-dir \"\\\$ranking_dir\" \\
            --write-rankings \\
            --bm25-cache \"'$MATERIALIZED_ROOT'/\\\$dataset/bm25_index_cache.pkl\" \\
            --score-fusion-sae-weight 1.0 \\
            --score-fusion-bm25-weight 0.35 \\
            --doc-active-k \"'$FEATURE_K'\" \\
            --query-active-k \"'$FEATURE_K'\" \\
            --max-df-ratio \"'$MAX_DF_RATIO'\" \\
            --query-batch-size 64 \\
            --doc-batch-size 2048 \\
            --device cuda

        python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
            --embedding-root \"\\\$surface\" \\
            --rankings \"\\\$ranking_dir/m110_full_corpus_rankings.jsonl\" \\
            --output-root \"\\\$rows_dir\" \\
            --candidate-k \"'$CANDIDATE_K'\" \\
            --source-top-k \"'$SOURCE_TOP_K'\" \\
            --split \"\\\$split_name\" \\
            --source-family \"'$RUN_NAME':\\\$dataset:\\\$qrel_splits\" \\
            --teacher-dense-weight 0.25 \\
            --teacher-fusion-rank-weight 0.25 \\
            --teacher-bm25-rank-weight 0.10 \\
            --teacher-bm25-sae-rank-weight 0.60 \\
            --teacher-sae-rank-weight 0.30 \\
            --keep-hard-negative-order \\
            --row-weight-bm25-sae-hit 0.70 \\
            --row-weight-dense-miss 4.00 \\
            --row-weight-score-low 3.00 \\
            --row-weight-not-retrieved 1.50
        input_args+=(--input-root \"\\\$rows_dir\")
    done
    rm -rf \"\\\$merged_root\"
    python3 scripts/research_sae_merge_candidate_rows.py \\
        \"\\\${input_args[@]}\" \\
        --output-root \"\\\$merged_root\" \\
        --corpus-root \"'$SURFACE_ROOT'/unused-corpus-root\" \\
        --source-prefix \"'$RUN_NAME':\\\$split_name\" \\
        --split \"\\\$split_name\" \\
        --write-filtered-corpus
}

if [ "$REUSE_EXISTING_ROWS" = "1" ]; then
    echo "[m152] using existing train/eval rows"
else
    build_rows_for_specs \"'$TRAIN_SPECS'\" train \"'$TRAIN_ROWS'\"
    build_rows_for_specs \"'$EVAL_SPECS'\" validation \"'$EVAL_ROWS'\"
fi

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \\
    --train-root \"'$TRAIN_ROWS'\" \\
    --eval-root \"'$EVAL_ROWS'\" \\
    --output-dir \"'$OUTPUT_DIR'\" \\
    --init-checkpoint \"'$STAGE_A_CKPT'\" \\
    --run-name \"'$RUN_NAME'\" \\
    --candidate-k \"'$CANDIDATE_K'\" \\
    --n-features 16384 \\
    --feature-k \"'$FEATURE_K'\" \\
    --retrieval-k \"'$RETRIEVAL_K'\" \\
    --steps \"'$STEPS'\" \\
    --st-after \"'$ST_AFTER'\" \\
    --batch-size \"'$BATCH_SIZE'\" \\
    --lr \"'$LR'\" \\
    --eval-every 250 \\
    --device cuda \\
    --clearml-project \"'$CLEARML_PROJECT'\" \\
    --clearml-task-name \"'$CLEARML_TASK_NAME'\" \\
    --fusion-normalize-sae \\
    --weighted-row-sampling \\
    --initial-sae-scale 1.0 \\
    --initial-bm25-scale 0.35 \\
    --loss-recall 1.4 \\
    --loss-single-ce 0.15 \\
    --loss-multi-ce 1.0 \\
    --loss-teacher-kl 0.15 \\
    --loss-complement 0.8 \\
    --loss-final-hard-pairwise 0.8 \\
    --loss-sae-hard-pairwise 0.8 \\
    --loss-reconstruction 0.02 \\
    --loss-k-budget 0.0 \\
    --loss-scale-regularization 0.02 \\
    --target-sae-scale 1.0 \\
    --target-bm25-scale 0.35 \\
    --hard-pairwise-top-negatives 64 \\
    --selection-hit-k 20 \\
    --selection-hit-weight 1.5 \\
    --selection-mrr-weight 1.0 \\
    --selection-scale-drift-weight 0.02

read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \\
        \"'$OUTPUT_DIR'/bm25sae_stageb_best.pt\"
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root \"'$CONTINUITY_EVAL_CORPUS'\" \\
    --checkpoint \"'$OUTPUT_DIR'/bm25sae_stageb_best.pt\" \\
    --output-dir \"'$FULL_EVAL_DIR'\" \\
    --write-rankings \\
    --bm25-cache \"'$CONTINUITY_BM25_CACHE'\" \\
    --bm25-rankings-cache \"'$CONTINUITY_EVAL_BASELINE'/m110_full_corpus_rankings.jsonl\" \\
    --score-fusion-sae-weight \"\\\$SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$BM25_WEIGHT\" \\
    --doc-active-k \"'$FEATURE_K'\" \\
    --query-active-k \"'$FEATURE_K'\" \\
    --max-df-ratio \"'$MAX_DF_RATIO'\" \\
    --query-batch-size 64 \\
    --doc-batch-size 2048 \\
    --device cuda

python3 scripts/research_sae_m130_miss_taxonomy.py \\
    --rankings \"'$FULL_EVAL_DIR'/m110_full_corpus_rankings.jsonl\" \\
    --output \"'$FULL_EVAL_DIR'/bm25sae_miss_taxonomy.json\"
' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG"
REMOTE
