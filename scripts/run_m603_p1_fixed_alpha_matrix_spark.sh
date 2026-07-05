#!/usr/bin/env bash
set -euo pipefail

# M603 / P1.1 fixed-alpha recall matrix.
# This evaluates fixed P1-a010 and P1-a0125 only.  It does not train or report
# a learned gate.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SURFACE="${SURFACE:-broad10}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m603-p1-fixed-alpha-matrix-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export USE_GPU="${USE_GPU:-0}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

DEFAULT_TASKS="ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval"
DEFAULT_TASKS+=",ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018"
DEFAULT_TASKS+=",HotpotQAHardNegatives,SCIDOCS,TRECCOVID"
DEFAULT_TASKS+=",Touche2020Retrieval.v3"
export TASKS="${TASKS:-$DEFAULT_TASKS}"

export TOP_K="${TOP_K:-1000}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export BM25_K1="${BM25_K1:-0.9}"
export BM25_B="${BM25_B:-0.4}"
export ALPHAS="${ALPHAS:-0.10,0.125}"
export BASELINE_ALPHA="${BASELINE_ALPHA:-0.10}"
export HELDOUT_FRACTION="${HELDOUT_FRACTION:-0.5}"
export M549_TAIL_TOP_K="${M549_TAIL_TOP_K:-768}"
export M549_TAIL_GAMMA="${M549_TAIL_GAMMA:-1.02562527}"
export TRANSFORM_BLOCK_SIZE="${TRANSFORM_BLOCK_SIZE:-4096}"

DEFAULT_COMPILER_CHECKPOINT="/home/huoju/leask/runs"
DEFAULT_COMPILER_CHECKPOINT+="/ii42-m549u-unified-output-compiler-v1"
DEFAULT_COMPILER_CHECKPOINT+="/m549u_active_locked_numpy_broad10_seed5532"
DEFAULT_COMPILER_CHECKPOINT+="/m549u_active_locked_numpy_broad10_seed5532.compiler.pt"
export COMPILER_CHECKPOINT="${COMPILER_CHECKPOINT:-$DEFAULT_COMPILER_CHECKPOINT}"
export COMPILER_NAME="${COMPILER_NAME:-m549u_active_locked}"
export COMPILER_DEVICE="${COMPILER_DEVICE:-cpu}"
export COMPILER_BATCH_SIZE="${COMPILER_BATCH_SIZE:-2048}"

export SEED="${SEED:-603}"
export RUN_NAME="${RUN_NAME:-m603_p1_fixed_alpha_${SURFACE}_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-${RUN_NAME}.md}"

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
    --surface "$SURFACE"
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --top-k "$TOP_K"
    --query-limit "$QUERY_LIMIT"
    --doc-limit "$DOC_LIMIT"
    --bm25-k1 "$BM25_K1"
    --bm25-b "$BM25_B"
    --alphas "$ALPHAS"
    --baseline-alpha "$BASELINE_ALPHA"
    --heldout-fraction "$HELDOUT_FRACTION"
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
    DOCKER_ARGS=(--rm --ipc=host)
    if [[ "$USE_GPU" == "1" ]]; then
        DOCKER_ARGS+=(--gpus all)
    fi
    docker run "${DOCKER_ARGS[@]}" \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m603_p1_fixed_alpha_matrix.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m603_p1_fixed_alpha_matrix.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
