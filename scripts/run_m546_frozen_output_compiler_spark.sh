#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m546-frozen-output-compiler-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export HF_HOME="${HF_HOME:-/home/huoju/leask/hf_cache}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export TASKS="${TASKS:-FiQA2018,ArguAna,SCIDOCS,TRECCOVID}"
export TARGET_MODE="${TARGET_MODE:-dense_signed}"
export MODEL_NAME="${MODEL_NAME:-perplexity-ai/pplx-embed-v1-0.6B}"
export MODEL_REVISION="${MODEL_REVISION:-main}"
export DEVICE="${DEVICE:-cuda}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export SUPPORT_PREFIX="${SUPPORT_PREFIX:-512}"
export SELECTION_PREFIX="${SELECTION_PREFIX:-256}"
export SELECTION_MODE="${SELECTION_MODE:-support_first}"
export COMPILER_HIDDEN_DIMS="${COMPILER_HIDDEN_DIMS:-0}"
export COMPILER_MODE="${COMPILER_MODE:-delta}"
export DELTA_SCALE="${DELTA_SCALE:-0.1}"
export MAX_DOC_ROWS_PER_TASK="${MAX_DOC_ROWS_PER_TASK:-20000}"
export EVAL_DOC_ROWS="${EVAL_DOC_ROWS:-2048}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
export PROJECT_BATCH_SIZE="${PROJECT_BATCH_SIZE:-16}"
export EPOCHS="${EPOCHS:-3}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-0}"
export EVAL_EVERY_STEPS="${EVAL_EVERY_STEPS:-0}"
export LEARNING_RATE="${LEARNING_RATE:-2e-5}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0}"
export SUPPORT_COSINE_WEIGHT="${SUPPORT_COSINE_WEIGHT:-2.0}"
export SUPPORT_MSE_WEIGHT="${SUPPORT_MSE_WEIGHT:-0.5}"
export SOFT_SUPPORT_KL_WEIGHT="${SOFT_SUPPORT_KL_WEIGHT:-0.75}"
export ACTIVE_MAGNITUDE_WEIGHT="${ACTIVE_MAGNITUDE_WEIGHT:-1.0}"
export ACTIVE_RANK_WEIGHT="${ACTIVE_RANK_WEIGHT:-0.0}"
export ACTIVE_RANK_MARGIN="${ACTIVE_RANK_MARGIN:-0.01}"
export ACTIVE_RANK_TEMPERATURE="${ACTIVE_RANK_TEMPERATURE:-0.05}"
export ACTIVE_RANK_NEGATIVES="${ACTIVE_RANK_NEGATIVES:-128}"
export ACTIVE_RANK_NEGATIVE_POOL="${ACTIVE_RANK_NEGATIVE_POOL:-support}"
export ACTIVE_BOUNDARY_WEIGHT="${ACTIVE_BOUNDARY_WEIGHT:-0.0}"
export ACTIVE_BOUNDARY_MARGIN="${ACTIVE_BOUNDARY_MARGIN:-0.005}"
export ACTIVE_BOUNDARY_TEMPERATURE="${ACTIVE_BOUNDARY_TEMPERATURE:-0.05}"
export ACTIVE_BOUNDARY_NEGATIVES="${ACTIVE_BOUNDARY_NEGATIVES:-32}"
export ACTIVE_FLOOR_SELECTION="${ACTIVE_FLOOR_SELECTION:-0}"
export ACTIVE_FLOOR_TOLERANCE="${ACTIVE_FLOOR_TOLERANCE:-0}"
export SUPPORT_FLOOR_SELECTION="${SUPPORT_FLOOR_SELECTION:-0}"
export SUPPORT_FLOOR_TOLERANCE="${SUPPORT_FLOOR_TOLERANCE:-0}"
export KL_IMPROVEMENT_SELECTION="${KL_IMPROVEMENT_SELECTION:-0}"
export KL_IMPROVEMENT_TOLERANCE="${KL_IMPROVEMENT_TOLERANCE:-0}"
export INACTIVE_WEIGHT="${INACTIVE_WEIGHT:-0.02}"
export SIGN_WEIGHT="${SIGN_WEIGHT:-0.25}"
export IDENTITY_ANCHOR_WEIGHT="${IDENTITY_ANCHOR_WEIGHT:-1.0}"
export STOP_ON_INITIAL_REGRESSION="${STOP_ON_INITIAL_REGRESSION:-1}"
export SEED="${SEED:-5460}"
export RUN_NAME="${RUN_NAME:-broad4_cap20k_delta_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-m546_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m546_${RUN_NAME}.md}"
export CHECKPOINT_NAME="${CHECKPOINT_NAME:-m546_${RUN_NAME}_compiler.pt}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT" \
    --output-root "$OUTPUT_ROOT" \
    --tasks "$TASKS" \
    --target-mode "$TARGET_MODE" \
    --model-name "$MODEL_NAME" \
    --model-revision "$MODEL_REVISION" \
    --fix-mistral-regex \
    --device "$DEVICE" \
    --active-dims "$ACTIVE_DIMS" \
    --support-prefix "$SUPPORT_PREFIX" \
    --selection-prefix "$SELECTION_PREFIX" \
    --selection-mode "$SELECTION_MODE" \
    --compiler-hidden-dims "$COMPILER_HIDDEN_DIMS" \
    --compiler-mode "$COMPILER_MODE" \
    --delta-scale "$DELTA_SCALE" \
    --max-doc-rows-per-task "$MAX_DOC_ROWS_PER_TASK" \
    --eval-doc-rows "$EVAL_DOC_ROWS" \
    --train-batch-size "$TRAIN_BATCH_SIZE" \
    --project-batch-size "$PROJECT_BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --max-train-steps "$MAX_TRAIN_STEPS" \
    --eval-every-steps "$EVAL_EVERY_STEPS" \
    --learning-rate "$LEARNING_RATE" \
    --weight-decay "$WEIGHT_DECAY" \
    --support-cosine-weight "$SUPPORT_COSINE_WEIGHT" \
    --support-mse-weight "$SUPPORT_MSE_WEIGHT" \
    --soft-support-kl-weight "$SOFT_SUPPORT_KL_WEIGHT" \
    --active-magnitude-weight "$ACTIVE_MAGNITUDE_WEIGHT" \
    --active-rank-weight "$ACTIVE_RANK_WEIGHT" \
    --active-rank-margin "$ACTIVE_RANK_MARGIN" \
    --active-rank-temperature "$ACTIVE_RANK_TEMPERATURE" \
    --active-rank-negatives "$ACTIVE_RANK_NEGATIVES" \
    --active-rank-negative-pool "$ACTIVE_RANK_NEGATIVE_POOL" \
    --active-boundary-weight "$ACTIVE_BOUNDARY_WEIGHT" \
    --active-boundary-margin "$ACTIVE_BOUNDARY_MARGIN" \
    --active-boundary-temperature "$ACTIVE_BOUNDARY_TEMPERATURE" \
    --active-boundary-negatives "$ACTIVE_BOUNDARY_NEGATIVES" \
    --inactive-weight "$INACTIVE_WEIGHT" \
    --sign-weight "$SIGN_WEIGHT" \
    --identity-anchor-weight "$IDENTITY_ANCHOR_WEIGHT" \
    --seed "$SEED" \
    --json-name "$JSON_NAME" \
    --report-name "$REPORT_NAME" \
    --checkpoint-name "$CHECKPOINT_NAME"
)

if [[ "$STOP_ON_INITIAL_REGRESSION" == "1" ]]; then
    ARGS+=(--stop-on-initial-regression)
fi

if [[ "$ACTIVE_FLOOR_SELECTION" == "1" ]]; then
    ARGS+=(
        --active-floor-selection
        --active-floor-tolerance "$ACTIVE_FLOOR_TOLERANCE"
    )
fi

if [[ "$SUPPORT_FLOOR_SELECTION" == "1" ]]; then
    ARGS+=(
        --support-floor-selection
        --support-floor-tolerance "$SUPPORT_FLOOR_TOLERANCE"
    )
fi

if [[ "$KL_IMPROVEMENT_SELECTION" == "1" ]]; then
    ARGS+=(
        --kl-improvement-selection
        --kl-improvement-tolerance "$KL_IMPROVEMENT_TOLERANCE"
    )
fi

if [[ "$USE_DOCKER" == "1" ]]; then
    exec docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -e HF_HOME="$HF_HOME" \
        -e TRANSFORMERS_CACHE="$HF_HOME" \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m546_frozen_output_compiler.py \
        "${ARGS[@]}"
fi

exec python3 scripts/research_sae_m546_frozen_output_compiler.py "${ARGS[@]}"
