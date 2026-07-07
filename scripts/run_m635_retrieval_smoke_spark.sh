#!/usr/bin/env bash
set -euo pipefail

# M635 retrieval smoke over generated output-compiler postings.
# This is still pre-native-DB and BM25-free; it exists to produce
# M603-compatible qrels metrics before shared15/native replay.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m635-p1p9-unified-output-compiler-v1}"
export RUN_NAME="${RUN_NAME:-m635_retrieval_smoke_seed6351}"
export CHECKPOINT="${CHECKPOINT:-$RUN_DIR/m635_p1p9_output_compiler_smoke_seed6351/m635_p1p9_output_compiler_smoke_seed6351.compiler.pt}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export DEVICE="${DEVICE:-cuda}"
export PROJECT_BATCH_SIZE="${PROJECT_BATCH_SIZE:-2048}"
export TOP_K="${TOP_K:-1000}"
export MAX_QUERIES_PER_TASK="${MAX_QUERIES_PER_TASK:-0}"
export DENSE_ANCHOR_ALPHAS="${DENSE_ANCHOR_ALPHAS:-0.01,0.025,0.05,0.10}"
export SEED="${SEED:-6352}"

if [[ -z "${SMOKE_TASKS:-}" ]]; then
    SMOKE_TASKS="FiQA2018"
    SMOKE_TASKS+=",SCIDOCS"
    SMOKE_TASKS+=",TRECCOVID"
    SMOKE_TASKS+=",ArguAna"
fi
export TASKS="${TASKS:-$SMOKE_TASKS}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --checkpoint "$CHECKPOINT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --device "$DEVICE"
    --project-batch-size "$PROJECT_BATCH_SIZE"
    --top-k "$TOP_K"
    --max-queries-per-task "$MAX_QUERIES_PER_TASK"
    --dense-anchor-alphas "$DENSE_ANCHOR_ALPHAS"
    --seed "$SEED"
)

if [[ "$USE_DOCKER" == "1" ]]; then
    DOCKER_GPU_ARGS=()
    if [[ "$DEVICE" == cuda* ]]; then
        DOCKER_GPU_ARGS=(--gpus all)
    fi
    exec docker run --rm "${DOCKER_GPU_ARGS[@]}" --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/evaluate_m635_output_compiler_smoke.py "${ARGS[@]}"
fi

exec python3 scripts/evaluate_m635_output_compiler_smoke.py "${ARGS[@]}"
