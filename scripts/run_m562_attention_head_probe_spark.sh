#!/usr/bin/env bash
set -euo pipefail

# M562 probes whether a frozen LM exposes query-focused retrieval heads under
# our candidate-document prompt.  It is the gate before any true DREAM-style
# differentiable attention-injection training.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m562-attention-head-probe-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export HF_HOME="${HF_HOME:-/home/huoju/leask/runs/hf-cache}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export TASKS="${TASKS:-FiQA2018,SCIDOCS,TRECCOVID}"
export LM_MODEL="${LM_MODEL:-distilgpt2}"
export LM_CACHE_DIR="${LM_CACHE_DIR:-$HF_HOME}"
export TEACHER_POOL_K="${TEACHER_POOL_K:-8}"
export RANDOM_NEGATIVES="${RANDOM_NEGATIVES:-8}"
export MAX_PROBE_GROUPS="${MAX_PROBE_GROUPS:-24}"
export MAX_DOC_TOKENS="${MAX_DOC_TOKENS:-48}"
export MAX_QUERY_TOKENS="${MAX_QUERY_TOKENS:-32}"
export MAX_TARGET_TOKENS="${MAX_TARGET_TOKENS:-64}"
export TOP_HEADS="${TOP_HEADS:-16}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export SEED="${SEED:-562}"
export RUN_NAME="${RUN_NAME:-distilgpt2_probe_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-m562_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m562_${RUN_NAME}.md}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --lm-model "$LM_MODEL"
    --lm-cache-dir "$LM_CACHE_DIR"
    --teacher-pool-k "$TEACHER_POOL_K"
    --random-negatives "$RANDOM_NEGATIVES"
    --max-probe-groups "$MAX_PROBE_GROUPS"
    --max-doc-tokens "$MAX_DOC_TOKENS"
    --max-query-tokens "$MAX_QUERY_TOKENS"
    --max-target-tokens "$MAX_TARGET_TOKENS"
    --top-heads "$TOP_HEADS"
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
        -e HF_HOME="$HF_HOME" \
        -e TRANSFORMERS_CACHE="$HF_HOME" \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m562_attention_head_probe.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m562_attention_head_probe.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
