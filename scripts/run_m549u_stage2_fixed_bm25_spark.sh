#!/usr/bin/env bash
set -euo pipefail

# Stage-2 compatibility control for M549U.  This reattaches the fixed M550
# BM25 z-blend after the first-stage compiler has matched M549.  It does not
# train a fusion model and does not tune alpha.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m549u-unified-output-compiler-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export TASKS="${TASKS:-ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3}"
export TOP_K="${TOP_K:-1000}"
export QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-32}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export BM25_K1="${BM25_K1:-0.9}"
export BM25_B="${BM25_B:-0.4}"
export ALPHA="${ALPHA:-0.10}"
export M549_TAIL_TOP_K="${M549_TAIL_TOP_K:-768}"
export M549_TAIL_GAMMA="${M549_TAIL_GAMMA:-1.02562527}"
export TRANSFORM_BLOCK_SIZE="${TRANSFORM_BLOCK_SIZE:-4096}"
export COMPILER_CHECKPOINT="${COMPILER_CHECKPOINT:-}"
export COMPILER_NAME="${COMPILER_NAME:-m549u_active_locked}"
export COMPILER_DEVICE="${COMPILER_DEVICE:-cpu}"
export COMPILER_BATCH_SIZE="${COMPILER_BATCH_SIZE:-2048}"
export SEED="${SEED:-5535}"
export RUN_NAME="${RUN_NAME:-m549u_stage2_fixed_bm25_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-m549u_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m549u_${RUN_NAME}.md}"

if [[ -z "$COMPILER_CHECKPOINT" ]]; then
    echo "COMPILER_CHECKPOINT is required" >&2
    exit 2
fi
if [[ ! -f "$COMPILER_CHECKPOINT" ]]; then
    echo "COMPILER_CHECKPOINT does not exist: $COMPILER_CHECKPOINT" >&2
    exit 2
fi

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --top-k "$TOP_K"
    --query-batch-size "$QUERY_BATCH_SIZE"
    --query-limit "$QUERY_LIMIT"
    --doc-limit "$DOC_LIMIT"
    --bm25-k1 "$BM25_K1"
    --bm25-b "$BM25_B"
    --alpha "$ALPHA"
    --m549-tail-top-k "$M549_TAIL_TOP_K"
    --m549-tail-gamma "$M549_TAIL_GAMMA"
    --transform-block-size "$TRANSFORM_BLOCK_SIZE"
    --compiler-checkpoint "$COMPILER_CHECKPOINT"
    --compiler-name "$COMPILER_NAME"
    --compiler-device "$COMPILER_DEVICE"
    --compiler-batch-size "$COMPILER_BATCH_SIZE"
    --seed "$SEED"
    --json-name "$JSON_NAME"
    --report-name "$REPORT_NAME"
)

if [[ "$USE_DOCKER" == "1" ]]; then
    docker run --rm --ipc=host \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m549u_stage2_fixed_bm25.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m549u_stage2_fixed_bm25.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
