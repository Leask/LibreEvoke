#!/usr/bin/env bash
set -euo pipefail

# Deterministic M549U first-stage encoder:
# raw JSONL text -> official ST/PPLX root -> M549 tail768 support vector.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export INPUT="${INPUT:?set INPUT to the source JSONL path}"
export OUTPUT="${OUTPUT:?set OUTPUT to the destination JSONL path}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
ST_PYDEPS_DEFAULT="/home/huoju/leask/runs/ii42-m505-model-side-compression-probe-v1/st_pydeps"
ST_PYDEPS_FALLBACK="/home/huoju/leask/runs/ii42-m549u-unified-output-compiler-v1/st_pydeps_from_spark1"
if [[ -z "${ST_PYDEPS:-}" ]]; then
    if [[ -d "$ST_PYDEPS_DEFAULT/sentence_transformers" ]]; then
        export ST_PYDEPS="$ST_PYDEPS_DEFAULT"
    elif [[ -d "$ST_PYDEPS_FALLBACK/sentence_transformers" ]]; then
        export ST_PYDEPS="$ST_PYDEPS_FALLBACK"
    else
        export ST_PYDEPS="$ST_PYDEPS_DEFAULT"
    fi
fi
export HF_HOME="${HF_HOME:-/home/huoju/leask/hf_cache}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export MODEL_NAME="${MODEL_NAME:-perplexity-ai/pplx-embed-v1-0.6B}"
export MODEL_REVISION="${MODEL_REVISION:-}"
export DEVICE="${DEVICE:-cuda}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-0}"
export MAX_TEXT_CHARS="${MAX_TEXT_CHARS:-6000}"
export LINE_START="${LINE_START:-1}"
export LINE_END="${LINE_END:-0}"
export TAIL_IDENTITY_DIMS="${TAIL_IDENTITY_DIMS:-768}"
export TAIL_GAMMA="${TAIL_GAMMA:-1.02562527}"
export COMPILER_NAME="${COMPILER_NAME:-tail768_1p025625}"
export COMPILER_CHECKPOINT="${COMPILER_CHECKPOINT:-}"
export COMPILER_DEVICE="${COMPILER_DEVICE:-}"
export SPARSE_ACTIVE_DIMS="${SPARSE_ACTIVE_DIMS:-0}"
export EMIT_PRODUCT_ATOMS="${EMIT_PRODUCT_ATOMS:-0}"
export PRODUCT_ATOM_ACTIVE_DIMS="${PRODUCT_ATOM_ACTIVE_DIMS:-0}"
export SEMANTIC_ATOM_SCALE="${SEMANTIC_ATOM_SCALE:-1.0}"
export SEMANTIC_ATOM_SOURCE="${SEMANTIC_ATOM_SOURCE:-1}"
export INCLUDE_ROOT="${INCLUDE_ROOT:-0}"
export RESUME="${RESUME:-0}"
export PROGRESS_EVERY="${PROGRESS_EVERY:-1000}"

mkdir -p "$(dirname "$OUTPUT")"

if [[ ! -d "$ST_PYDEPS/sentence_transformers" ]]; then
    echo "ST_PYDEPS does not contain sentence_transformers: $ST_PYDEPS" >&2
    echo "Set ST_PYDEPS to a valid dependency directory before running." >&2
    exit 2
fi

ARGS=(
    --input "$INPUT"
    --output "$OUTPUT"
    --model-name "$MODEL_NAME"
    --device "$DEVICE"
    --batch-size "$BATCH_SIZE"
    --max-seq-length "$MAX_SEQ_LENGTH"
    --max-text-chars "$MAX_TEXT_CHARS"
    --line-start "$LINE_START"
    --line-end "$LINE_END"
    --tail-identity-dims "$TAIL_IDENTITY_DIMS"
    --tail-gamma "$TAIL_GAMMA"
    --compiler-name "$COMPILER_NAME"
    --sparse-active-dims "$SPARSE_ACTIVE_DIMS"
    --progress-every "$PROGRESS_EVERY"
)

if [[ -n "$MODEL_REVISION" ]]; then
    ARGS+=(--model-revision "$MODEL_REVISION")
fi

if [[ -n "$COMPILER_CHECKPOINT" ]]; then
    ARGS+=(--compiler-checkpoint "$COMPILER_CHECKPOINT")
fi

if [[ -n "$COMPILER_DEVICE" ]]; then
    ARGS+=(--compiler-device "$COMPILER_DEVICE")
fi

if [[ "$EMIT_PRODUCT_ATOMS" == "1" ]]; then
    ARGS+=(--emit-product-atoms)
    if [[ "$PRODUCT_ATOM_ACTIVE_DIMS" != "0" ]]; then
        ARGS+=(--product-atom-active-dims "$PRODUCT_ATOM_ACTIVE_DIMS")
    fi
    ARGS+=(--semantic-atom-scale "$SEMANTIC_ATOM_SCALE")
    ARGS+=(--semantic-atom-source "$SEMANTIC_ATOM_SOURCE")
fi

if [[ "$INCLUDE_ROOT" == "1" ]]; then
    ARGS+=(--include-root)
fi

if [[ "$RESUME" == "1" ]]; then
    ARGS+=(--resume)
fi

if [[ "$USE_DOCKER" == "1" ]]; then
    exec docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -e PYTHONPATH=/workspace/scripts:/stdeps:/deps \
        -e HF_HOME="$HF_HOME" \
        -e TRANSFORMERS_CACHE="$HF_HOME" \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -v "$ST_PYDEPS":/stdeps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m549u_encode_jsonl.py "${ARGS[@]}"
fi

exec python3 scripts/research_sae_m549u_encode_jsonl.py "${ARGS[@]}"
