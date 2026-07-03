#!/usr/bin/env bash
set -euo pipefail

# M549U first-stage broader streaming validation.  This deliberately excludes
# BM25, fusion, qrels-specific training, and dataset-specific selection.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m549u-unified-output-compiler-v1}"
export RUN_NAME="${RUN_NAME:-m549u_streaming_broader_seed5537}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export TASKS="${TASKS:-nfcorpus,scifact}"
export TRANSFORMS="${TRANSFORMS:-tail768_1p025625=tail:768:1.02562527}"
export COMPILER_CHECKPOINTS="${COMPILER_CHECKPOINTS:-}"
export TOP_K="${TOP_K:-1000}"
export QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
export DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
export COMPILER_BATCH_SIZE="${COMPILER_BATCH_SIZE:-2048}"
export DEVICE="${DEVICE:-cuda}"
export COMPILER_DEVICE="${COMPILER_DEVICE:-}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export SEED="${SEED:-5537}"
export JSON_NAME="${JSON_NAME:-m549u_streaming_broader.json}"
export REPORT_NAME="${REPORT_NAME:-m549u_streaming_broader.md}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --transforms "$TRANSFORMS"
    --compiler-checkpoints "$COMPILER_CHECKPOINTS"
    --top-k "$TOP_K"
    --query-batch-size "$QUERY_BATCH_SIZE"
    --doc-batch-size "$DOC_BATCH_SIZE"
    --compiler-batch-size "$COMPILER_BATCH_SIZE"
    --device "$DEVICE"
    --compiler-device "$COMPILER_DEVICE"
    --query-limit "$QUERY_LIMIT"
    --doc-limit "$DOC_LIMIT"
    --seed "$SEED"
    --json-name "$JSON_NAME"
    --report-name "$REPORT_NAME"
)

if [[ "$USE_DOCKER" == "1" ]]; then
    docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m549u_streaming_broader_eval.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m549u_streaming_broader_eval.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
