#!/usr/bin/env bash

set -euo pipefail

# Narrow M152 runner for the verified prebuilt qrels-backed candidate rows.
# It avoids the row-building path and uses host/container job scripts to keep
# tmux/docker quoting simple and debuggable.

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-bm25sae-m152-broad-supervised-stageb-b0-lite-v2}"
SESSION="${SESSION:-bm25sae_m152_broad_supervised_stageb_b0_lite_v2}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/bm25sae-m152-broad-supervised-stageb-b0-lite-v1-candidate-rows.backup.20260601-111024}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/bm25sae-m152-broad-supervised-stageb-b0-lite-v1-eval-candidate-rows.backup.20260601-111024}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"

STAGE_A_RUN="${STAGE_A_RUN:-bm25sae-m150-pplx16384k96-stagea-v1}"
STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_best.pt}"
CONTINUITY_EVAL_CORPUS="${CONTINUITY_EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
CONTINUITY_EVAL_BASELINE="${CONTINUITY_EVAL_BASELINE:-$RUNS_ROOT/bm25sae-m150-pplx16384k96-stageb-fusionnorm-v1-dense-baseline}"
CONTINUITY_BM25_CACHE="${CONTINUITY_BM25_CACHE:-$CONTINUITY_EVAL_CORPUS/bm25_index_cache.pkl}"
FULL_EVAL_DIR="${FULL_EVAL_DIR:-$RUNS_ROOT/$RUN_NAME-full-corpus-eval}"

STEPS="${STEPS:-4000}"
BATCH_SIZE="${BATCH_SIZE:-6}"
LR="${LR:-3.0e-5}"
ST_AFTER="${ST_AFTER:-2600}"
CANDIDATE_K="${CANDIDATE_K:-192}"
FEATURE_K="${FEATURE_K:-128}"
RETRIEVAL_K="${RETRIEVAL_K:-100}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"

ssh "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    DIFFSAE_DIR="$DIFFSAE_DIR" \
    RUNS_ROOT="$RUNS_ROOT" \
    LOG_ROOT="$LOG_ROOT" \
    CLEARML_ENV="$CLEARML_ENV" \
    CONTAINER_HOME="$CONTAINER_HOME" \
    IMAGE="$IMAGE" \
    RUN_NAME="$RUN_NAME" \
    SESSION="$SESSION" \
    CONTAINER="$CONTAINER" \
    LOG="$LOG" \
    TRAIN_ROWS="$TRAIN_ROWS" \
    EVAL_ROWS="$EVAL_ROWS" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    STAGE_A_CKPT="$STAGE_A_CKPT" \
    CONTINUITY_EVAL_CORPUS="$CONTINUITY_EVAL_CORPUS" \
    CONTINUITY_EVAL_BASELINE="$CONTINUITY_EVAL_BASELINE" \
    CONTINUITY_BM25_CACHE="$CONTINUITY_BM25_CACHE" \
    FULL_EVAL_DIR="$FULL_EVAL_DIR" \
    STEPS="$STEPS" \
    BATCH_SIZE="$BATCH_SIZE" \
    LR="$LR" \
    ST_AFTER="$ST_AFTER" \
    CANDIDATE_K="$CANDIDATE_K" \
    FEATURE_K="$FEATURE_K" \
    RETRIEVAL_K="$RETRIEVAL_K" \
    MAX_DF_RATIO="$MAX_DF_RATIO" \
    'bash -s' <<'REMOTE'
set -euo pipefail

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME"
for file in \
    "$TRAIN_ROWS/candidate_rows.jsonl" \
    "$EVAL_ROWS/candidate_rows.jsonl" \
    "$STAGE_A_CKPT" \
    "$CLEARML_ENV"; do
    if [ ! -f "$file" ]; then
        echo "missing required file: $file" >&2
        exit 1
    fi
done

tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
for path in "$OUTPUT_DIR" "$FULL_EVAL_DIR"; do
    if [ -d "$path" ]; then
        mv "$path" "$path.backup.$(date +%Y%m%d-%H%M%S)"
    fi
done

JOB_DIR="$RUNS_ROOT/$RUN_NAME-job"
JOB_SCRIPT="$JOB_DIR/container_job.sh"
HOST_SCRIPT="$JOB_DIR/host_job.sh"
mkdir -p "$JOB_DIR"

cat > "$JOB_SCRIPT" <<'JOB'
#!/usr/bin/env bash
set -euo pipefail

source /clearml_env.sh || true
export CLEARML_CONFIG_FILE=/container-home/clearml.conf
python3 -m pip install --quiet --user clearml
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --train-root "$TRAIN_ROWS" \
    --eval-root "$EVAL_ROWS" \
    --output-dir "$OUTPUT_DIR" \
    --init-checkpoint "$STAGE_A_CKPT" \
    --run-name "$RUN_NAME" \
    --candidate-k "$CANDIDATE_K" \
    --n-features 16384 \
    --feature-k "$FEATURE_K" \
    --retrieval-k "$RETRIEVAL_K" \
    --steps "$STEPS" \
    --st-after "$ST_AFTER" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LR" \
    --eval-every 250 \
    --device cuda \
    --clearml-project psql_bm25s_sae/M152 \
    --clearml-task-name "$RUN_NAME" \
    --fusion-normalize-sae \
    --weighted-row-sampling \
    --initial-sae-scale 1.0 \
    --initial-bm25-scale 0.35 \
    --loss-recall 1.4 \
    --loss-single-ce 0.15 \
    --loss-multi-ce 1.0 \
    --loss-teacher-kl 0.15 \
    --loss-complement 0.8 \
    --loss-final-hard-pairwise 0.8 \
    --loss-sae-hard-pairwise 0.8 \
    --loss-reconstruction 0.02 \
    --loss-k-budget 0.0 \
    --loss-scale-regularization 0.02 \
    --target-sae-scale 1.0 \
    --target-bm25-scale 0.35 \
    --hard-pairwise-top-negatives 64 \
    --selection-hit-k 20 \
    --selection-hit-weight 1.5 \
    --selection-mrr-weight 1.0 \
    --selection-scale-drift-weight 0.02

read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py \
        "$OUTPUT_DIR/bm25sae_stageb_best.pt"
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
    --corpus-root "$CONTINUITY_EVAL_CORPUS" \
    --checkpoint "$OUTPUT_DIR/bm25sae_stageb_best.pt" \
    --output-dir "$FULL_EVAL_DIR" \
    --write-rankings \
    --bm25-cache "$CONTINUITY_BM25_CACHE" \
    --bm25-rankings-cache "$CONTINUITY_EVAL_BASELINE/m110_full_corpus_rankings.jsonl" \
    --score-fusion-sae-weight "$SAE_WEIGHT" \
    --score-fusion-bm25-weight "$BM25_WEIGHT" \
    --doc-active-k "$FEATURE_K" \
    --query-active-k "$FEATURE_K" \
    --max-df-ratio "$MAX_DF_RATIO" \
    --query-batch-size 64 \
    --doc-batch-size 2048 \
    --device cuda

python3 scripts/research_sae_m130_miss_taxonomy.py \
    --rankings "$FULL_EVAL_DIR/m110_full_corpus_rankings.jsonl" \
    --output "$FULL_EVAL_DIR/bm25sae_miss_taxonomy.json"
JOB
chmod +x "$JOB_SCRIPT"

cat > "$HOST_SCRIPT" <<HOST
#!/usr/bin/env bash
set -euo pipefail

docker run --rm \\
    --name "$CONTAINER" \\
    --gpus all \\
    --ipc=host \\
    --shm-size 8g \\
    --ulimit memlock=-1 \\
    --ulimit stack=67108864 \\
    -e HOME=/container-home \\
    -e RUN_NAME="$RUN_NAME" \\
    -e TRAIN_ROWS="$TRAIN_ROWS" \\
    -e EVAL_ROWS="$EVAL_ROWS" \\
    -e OUTPUT_DIR="$OUTPUT_DIR" \\
    -e STAGE_A_CKPT="$STAGE_A_CKPT" \\
    -e CONTINUITY_EVAL_CORPUS="$CONTINUITY_EVAL_CORPUS" \\
    -e CONTINUITY_EVAL_BASELINE="$CONTINUITY_EVAL_BASELINE" \\
    -e CONTINUITY_BM25_CACHE="$CONTINUITY_BM25_CACHE" \\
    -e FULL_EVAL_DIR="$FULL_EVAL_DIR" \\
    -e STEPS="$STEPS" \\
    -e BATCH_SIZE="$BATCH_SIZE" \\
    -e LR="$LR" \\
    -e ST_AFTER="$ST_AFTER" \\
    -e CANDIDATE_K="$CANDIDATE_K" \\
    -e FEATURE_K="$FEATURE_K" \\
    -e RETRIEVAL_K="$RETRIEVAL_K" \\
    -e MAX_DF_RATIO="$MAX_DF_RATIO" \\
    -v "$CONTAINER_HOME:/container-home" \\
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \\
    -v "$REPO_DIR:/workspace" \\
    -v "$DIFFSAE_DIR:/diffsae-codex" \\
    -v "$REMOTE_ROOT:$REMOTE_ROOT" \\
    -w /workspace \\
    "$IMAGE" \\
    bash "$JOB_SCRIPT" 2>&1 | tee "$LOG"
HOST
chmod +x "$HOST_SCRIPT"

tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT'"
echo "started $SESSION; log=$LOG"
REMOTE
