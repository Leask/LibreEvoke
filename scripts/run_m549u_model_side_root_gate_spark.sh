#!/usr/bin/env bash
set -euo pipefail

# M549U.1 root gate:
# raw text -> official ST/PPLX int8 root -> M549 tail768 transform.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m549u-unified-output-compiler-v1}"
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
export TASKS="${TASKS:-ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3}"
export MODEL_NAME="${MODEL_NAME:-perplexity-ai/pplx-embed-v1-0.6B}"
export MODEL_REVISION="${MODEL_REVISION:-}"
export DEVICE="${DEVICE:-cuda}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-0}"
export MAX_CHARS="${MAX_CHARS:-6000}"
export SAMPLE_DOCS="${SAMPLE_DOCS:-512}"
export SAMPLE_QUERIES="${SAMPLE_QUERIES:-64}"
export SAMPLE_SEED_MODE="${SAMPLE_SEED_MODE:-fixed_offsets}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export TOP_K_VALUES="${TOP_K_VALUES:-10,50,100}"
export SEED="${SEED:-5495}"
export RUN_NAME="${RUN_NAME:-m549u_model_side_root_gate_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-${RUN_NAME}.json}"
export PARTIAL_JSON_NAME="${PARTIAL_JSON_NAME:-${RUN_NAME}.partial.json}"
export REPORT_NAME="${REPORT_NAME:-${RUN_NAME}.md}"
export ENCODE_PROGRESS_EVERY="${ENCODE_PROGRESS_EVERY:-25}"
export RESUME_PARTIAL="${RESUME_PARTIAL:-0}"

mkdir -p "$OUTPUT_ROOT"

if [[ ! -d "$ST_PYDEPS/sentence_transformers" ]]; then
    echo "ST_PYDEPS does not contain sentence_transformers: $ST_PYDEPS" >&2
    echo "Set ST_PYDEPS to a valid dependency directory before running." >&2
    exit 2
fi

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --model-name "$MODEL_NAME"
    --device "$DEVICE"
    --batch-size "$BATCH_SIZE"
    --max-seq-length "$MAX_SEQ_LENGTH"
    --max-chars "$MAX_CHARS"
    --sample-docs "$SAMPLE_DOCS"
    --sample-queries "$SAMPLE_QUERIES"
    --sample-seed-mode "$SAMPLE_SEED_MODE"
    --active-dims "$ACTIVE_DIMS"
    --top-k-values "$TOP_K_VALUES"
    --seed "$SEED"
    --encode-progress-every "$ENCODE_PROGRESS_EVERY"
    --json-name "$JSON_NAME"
    --partial-json-name "$PARTIAL_JSON_NAME"
    --report-name "$REPORT_NAME"
)

if [[ -n "$MODEL_REVISION" ]]; then
    ARGS+=(--model-revision "$MODEL_REVISION")
fi

if [[ "$RESUME_PARTIAL" == "1" ]]; then
    ARGS+=(--resume-partial)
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
        python scripts/research_sae_m549u_model_side_root_gate.py \
        "${ARGS[@]}"
fi

exec python3 scripts/research_sae_m549u_model_side_root_gate.py "${ARGS[@]}"
