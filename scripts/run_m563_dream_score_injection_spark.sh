#!/usr/bin/env bash
set -euo pipefail

# M563 is the first true DREAM-style score-injection canary.  It injects
# posting-encoder candidate weights into selected frozen-LM attention heads and
# updates only the posting encoder.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m563-dream-score-injection-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export HF_HOME="${HF_HOME:-/home/huoju/leask/runs/hf-cache}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export TASKS="${TASKS:-FiQA2018,SCIDOCS,TRECCOVID}"
export LM_MODEL="${LM_MODEL:-distilgpt2}"
export LM_CACHE_DIR="${LM_CACHE_DIR:-$HF_HOME}"
export SELECTED_HEADS="${SELECTED_HEADS:-4:1,4:0,3:7,3:1,4:2}"
export TEACHER_POOL_K="${TEACHER_POOL_K:-8}"
export RANDOM_NEGATIVES="${RANDOM_NEGATIVES:-8}"
export MAX_TRAIN_GROUPS="${MAX_TRAIN_GROUPS:-32}"
export EPOCHS="${EPOCHS:-2}"
export INJECTION_GATE="${INJECTION_GATE:-0.35}"
export INJECTION_TEMPERATURE="${INJECTION_TEMPERATURE:-0.05}"
export LM_LOSS_WEIGHT="${LM_LOSS_WEIGHT:-1.0}"
export ANCHOR_LISTWISE_WEIGHT="${ANCHOR_LISTWISE_WEIGHT:-0.25}"
export TOP1_WEIGHT="${TOP1_WEIGHT:-0.0}"
export PAIRWISE_WEIGHT="${PAIRWISE_WEIGHT:-0.0}"
export PAIRWISE_WINNERS="${PAIRWISE_WINNERS:-24}"
export PAIRWISE_SCALE="${PAIRWISE_SCALE:-10.0}"
export SUPPORT_WEIGHT="${SUPPORT_WEIGHT:-0.5}"
export HIDDEN_DIMS="${HIDDEN_DIMS:-768}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-0.0125}"
export COORDINATE_GAIN_CLIP="${COORDINATE_GAIN_CLIP:-0.0}"
export LEARNING_RATE="${LEARNING_RATE:-0.0003}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export MAX_DOC_TOKENS="${MAX_DOC_TOKENS:-48}"
export MAX_QUERY_TOKENS="${MAX_QUERY_TOKENS:-32}"
export MAX_TARGET_TOKENS="${MAX_TARGET_TOKENS:-64}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export SEED="${SEED:-563}"
export RUN_NAME="${RUN_NAME:-distilgpt2_inject_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-m563_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m563_${RUN_NAME}.md}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --lm-model "$LM_MODEL"
    --lm-cache-dir "$LM_CACHE_DIR"
    --selected-heads "$SELECTED_HEADS"
    --teacher-pool-k "$TEACHER_POOL_K"
    --random-negatives "$RANDOM_NEGATIVES"
    --max-train-groups "$MAX_TRAIN_GROUPS"
    --epochs "$EPOCHS"
    --injection-gate "$INJECTION_GATE"
    --injection-temperature "$INJECTION_TEMPERATURE"
    --lm-loss-weight "$LM_LOSS_WEIGHT"
    --anchor-listwise-weight "$ANCHOR_LISTWISE_WEIGHT"
    --top1-weight "$TOP1_WEIGHT"
    --pairwise-weight "$PAIRWISE_WEIGHT"
    --pairwise-winners "$PAIRWISE_WINNERS"
    --pairwise-scale "$PAIRWISE_SCALE"
    --support-weight "$SUPPORT_WEIGHT"
    --hidden-dims "$HIDDEN_DIMS"
    --residual-scale "$RESIDUAL_SCALE"
    --coordinate-gain-clip "$COORDINATE_GAIN_CLIP"
    --learning-rate "$LEARNING_RATE"
    --active-dims "$ACTIVE_DIMS"
    --max-doc-tokens "$MAX_DOC_TOKENS"
    --max-query-tokens "$MAX_QUERY_TOKENS"
    --max-target-tokens "$MAX_TARGET_TOKENS"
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
        python scripts/research_sae_m563_dream_score_injection.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m563_dream_score_injection.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
