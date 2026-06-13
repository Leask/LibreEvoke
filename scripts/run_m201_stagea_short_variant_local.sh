#!/usr/bin/env bash

set -euo pipefail

# Launch one M201 Stage-A short variant in a detached tmux session.
#
# Usage:
#   VARIANT=f1 scripts/run_m201_stagea_short_variant_local.sh
#
# Variants:
#   f0  A2/control rerun with step checkpoints and M201 logging only.
#   f1  IDF-aware TopK selection.
#   f2  IDF-aware TopK + query scan-cost loss.
#   f3  IDF-aware TopK + query scan-cost + high-DF value loss.
#   f4  Same as f3, but expects caller-provided A2-lite document/query lists.

REPO_DIR="${REPO_DIR:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-/home/huoju/leask/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
LOG_ROOT="${LOG_ROOT:-/home/huoju/leask/logs}"
CONTAINER_HOME="${CONTAINER_HOME:-/home/huoju/leask/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

VARIANT="${VARIANT:-f1}"
SEED="${SEED:-2010}"
MAX_STEPS="${MAX_STEPS:-5000}"
SCHEDULE_TOTAL_STEPS="${SCHEDULE_TOTAL_STEPS:-20000}"
EXPECTED_RECORDS="${EXPECTED_RECORDS:-1198395}"
BATCH_SIZE="${BATCH_SIZE:-384}"
N_FEATURES="${N_FEATURES:-16384}"
FEATURE_K="${FEATURE_K:-96}"
TOPK_ITERS="${TOPK_ITERS:-24}"
PRECISION="${PRECISION:-bf16}"
TORCH_COMPILE="${TORCH_COMPILE:-0}"
ADAMW_FUSED="${ADAMW_FUSED:-1}"

DF_RESERVOIR_DOCS="${DF_RESERVOIR_DOCS:-100000}"
DF_RESERVOIR_QUERIES="${DF_RESERVOIR_QUERIES:-5000}"
DF_RESERVOIR_REFRESH_EVERY="${DF_RESERVOIR_REFRESH_EVERY:-1000}"
DF_RESERVOIR_BATCH_SIZE="${DF_RESERVOIR_BATCH_SIZE:-512}"
SAVE_STEP_CHECKPOINTS_EVERY="${SAVE_STEP_CHECKPOINTS_EVERY:-1000}"
CHECKPOINT_BEST_MIN_STEP="${CHECKPOINT_BEST_MIN_STEP:-2500}"

DOCUMENTS="${DOCUMENTS:-$RUNS_ROOT/m130-pplx-all-data-corpus/documents.jsonl}"
QUERIES="${QUERIES:-$RUNS_ROOT/m130-pplx-all-data-corpus/queries.jsonl}"
DOCUMENTS_LIST="${DOCUMENTS_LIST:-}"
QUERIES_LIST="${QUERIES_LIST:-}"
CANDIDATE_EVAL_ROOT="${CANDIDATE_EVAL_ROOT:-$RUNS_ROOT/bm25sae-pplx-all-data-eval-candidate-rows}"
STREAM_MODE="${STREAM_MODE:-}"

case "$VARIANT" in
    f0)
        RUN_NAME="${RUN_NAME:-bm25sae-m201-f0-b0-a2-control-stepckpt-seed$SEED}"
        M201_ARGS=""
        ;;
    f1)
        RUN_NAME="${RUN_NAME:-bm25sae-m201-f1-b0-a2-idftopk-seed$SEED}"
        M201_ARGS="--idf-topk-query-alpha 0.10 --idf-topk-doc-alpha 0.05"
        ;;
    f2)
        RUN_NAME="${RUN_NAME:-bm25sae-m201-f2-b0-a2-idftopk-qscan-seed$SEED}"
        M201_ARGS="--idf-topk-query-alpha 0.10 --idf-topk-doc-alpha 0.05 --weight-qscan 0.03"
        ;;
    f3)
        RUN_NAME="${RUN_NAME:-bm25sae-m201-f3-b0-a2-idftopk-qscan-value-seed$SEED}"
        M201_ARGS="--idf-topk-query-alpha 0.10 --idf-topk-doc-alpha 0.05 --weight-qscan 0.03 --weight-highdf-value 0.01 --highdf-value-gamma 1.0"
        ;;
    f4)
        if [ -z "$DOCUMENTS_LIST" ] || [ -z "$QUERIES_LIST" ]; then
            echo "VARIANT=f4 requires DOCUMENTS_LIST and QUERIES_LIST for the A2-lite schedule manifest" >&2
            exit 1
        fi
        RUN_NAME="${RUN_NAME:-bm25sae-m201-f4-b0-a2lite-idftopk-qscan-value-seed$SEED}"
        M201_ARGS="--idf-topk-query-alpha 0.10 --idf-topk-doc-alpha 0.05 --weight-qscan 0.03 --weight-highdf-value 0.01 --highdf-value-gamma 1.0"
        ;;
    *)
        echo "unknown VARIANT=$VARIANT; expected f0, f1, f2, f3, or f4" >&2
        exit 1
        ;;
esac

SESSION="${SESSION:-${RUN_NAME//[^A-Za-z0-9_]/_}}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/m201/$RUN_NAME}"
LOG="${LOG:-$LOG_ROOT/$RUN_NAME.log}"

DATA_ARGS=""
if [ -n "$DOCUMENTS_LIST" ]; then
    DATA_ARGS="$DATA_ARGS --documents-list '$DOCUMENTS_LIST'"
else
    DATA_ARGS="$DATA_ARGS --documents '$DOCUMENTS'"
fi
if [ -n "$QUERIES_LIST" ]; then
    DATA_ARGS="$DATA_ARGS --queries-list '$QUERIES_LIST'"
else
    DATA_ARGS="$DATA_ARGS --queries '$QUERIES'"
fi

if [ -z "$STREAM_MODE" ]; then
    if [ -n "$DOCUMENTS_LIST" ] || [ -n "$QUERIES_LIST" ]; then
        STREAM_MODE="combined_row_weighted"
    else
        STREAM_MODE="legacy_doc_query"
    fi
fi

CANDIDATE_ARGS=""
if [ -f "$CANDIDATE_EVAL_ROOT/candidate_rows.jsonl" ]; then
    CANDIDATE_ARGS="--candidate-eval-root '$CANDIDATE_EVAL_ROOT' --candidate-eval-k 80"
else
    echo "candidate eval disabled; missing $CANDIDATE_EVAL_ROOT/candidate_rows.jsonl" >&2
fi

COMPILE_ARGS=""
if [ "$TORCH_COMPILE" = "1" ]; then
    COMPILE_ARGS="$COMPILE_ARGS --torch-compile --torch-compile-backend inductor --torch-compile-mode reduce-overhead"
fi

FUSED_ARGS=""
if [ "$ADAMW_FUSED" = "1" ]; then
    FUSED_ARGS="--adamw-fused"
fi

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME" "$(dirname "$OUTPUT_DIR")"

if [ -d "$OUTPUT_DIR" ]; then
    echo "refusing to overwrite existing output dir: $OUTPUT_DIR" >&2
    exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session already exists: $SESSION" >&2
    exit 1
fi

tmux new-session -d -s "$SESSION" "
docker run --rm \
  --name '$SESSION' \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --user \"\$(id -u):\$(id -g)\" \
  -e HOME=/container-home \
  -e PYTHONPATH=/workspace/scripts:/diffsae-codex/src \
  -v '$CONTAINER_HOME:/container-home' \
  -v '$REPO_DIR:/workspace' \
  -v '$DIFFSAE_DIR:/diffsae-codex' \
  -v '$RUNS_ROOT:$RUNS_ROOT' \
  -w /workspace \
  '$IMAGE' \
  bash -lc \"python3 scripts/research_sae_m130_bm25sae_stage_a_pretrain.py \
    $DATA_ARGS \
    --output-dir '$OUTPUT_DIR' \
    --run-name '$RUN_NAME' \
    --n-features '$N_FEATURES' \
    --feature-k '$FEATURE_K' \
    --batch-size '$BATCH_SIZE' \
    --max-steps '$MAX_STEPS' \
    --schedule-total-steps '$SCHEDULE_TOTAL_STEPS' \
    --expected-records '$EXPECTED_RECORDS' \
    --stream-mode '$STREAM_MODE' \
    --topk-iters '$TOPK_ITERS' \
    --precision '$PRECISION' \
    --device cuda \
    --checkpoint-selection m201_gate \
    --df-reservoir-docs '$DF_RESERVOIR_DOCS' \
    --df-reservoir-queries '$DF_RESERVOIR_QUERIES' \
    --df-reservoir-batch-size '$DF_RESERVOIR_BATCH_SIZE' \
    --df-reservoir-refresh-every '$DF_RESERVOIR_REFRESH_EVERY' \
    --save-step-checkpoints-every '$SAVE_STEP_CHECKPOINTS_EVERY' \
    --checkpoint-best-min-step '$CHECKPOINT_BEST_MIN_STEP' \
    --seed '$SEED' \
    $M201_ARGS \
    $COMPILE_ARGS \
    $FUSED_ARGS \
    $CANDIDATE_ARGS \
    \${EXTRA_ARGS:-}\" \
  2>&1 | tee '$LOG'
"

echo "started $SESSION"
echo "variant=$VARIANT"
echo "log=$LOG"
echo "output=$OUTPUT_DIR"
