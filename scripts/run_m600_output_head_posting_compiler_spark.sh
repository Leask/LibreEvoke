#!/usr/bin/env bash
set -euo pipefail

# M600 is a narrow first-stage output-head/posting-compiler validation:
# frozen dense rows, trainable output head, no BM25, no qrels in training,
# no frozen LLM judge.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/ii42-m566-m551-official1024-root-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m600-output-head-posting-compiler-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

export TASKS="${TASKS:-fiqa,scidocs,scifact,trec-covid}"
export VARIANTS="${VARIANTS:-shared_locked_support_residual}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-256}"
export PREFIX="${PREFIX:-256}"
export BUDGET="${BUDGET:-0.08}"
export SELECTION_MIN_K="${SELECTION_MIN_K:-100}"
export TOP_K="${TOP_K:-1000}"
export TEACHER_SOURCE="${TEACHER_SOURCE:-exact_dense}"
export TEACHER_TARGET_MODE="${TEACHER_TARGET_MODE:-query_dense}"
export TEACHER_POOL_K="${TEACHER_POOL_K:-128}"
export TEACHER_TEMPERATURE="${TEACHER_TEMPERATURE:-0.035}"
export STUDENT_TEMPERATURE="${STUDENT_TEMPERATURE:-0.070}"
export RANDOM_NEGATIVES="${RANDOM_NEGATIVES:-128}"
export NEGATIVE_MODE="${NEGATIVE_MODE:-mixed}"
export HARD_NEGATIVE_POOL_K="${HARD_NEGATIVE_POOL_K:-512}"
export HARD_NEGATIVE_RATIO="${HARD_NEGATIVE_RATIO:-0.5}"
export TRAIN_QUERY_FRACTION="${TRAIN_QUERY_FRACTION:-0.6}"
export SELECTOR_QUERY_FRACTION="${SELECTOR_QUERY_FRACTION:-0.0}"
export MAX_TRAIN_GROUPS="${MAX_TRAIN_GROUPS:-512}"
export EPOCHS="${EPOCHS:-4}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.20}"
export HIDDEN_DIMS="${HIDDEN_DIMS:-384}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-0.0125}"
export COORDINATE_GAIN_CLIP="${COORDINATE_GAIN_CLIP:-0.0}"
export LEARNING_RATE="${LEARNING_RATE:-0.0003}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.00001}"
export LISTWISE_WEIGHT="${LISTWISE_WEIGHT:-1.0}"
export SCORE_WEIGHT="${SCORE_WEIGHT:-0.05}"
export SUPPORT_WEIGHT="${SUPPORT_WEIGHT:-1.0}"
export MAX_SUPPORT_LOSS="${MAX_SUPPORT_LOSS:-0.002}"
export MIN_ACTIVE_RECALL="${MIN_ACTIVE_RECALL:-0.999}"
export RANK_GUARD_K="${RANK_GUARD_K:-10}"
export MAX_TEACHER_TOPK_RECALL_DROP="${MAX_TEACHER_TOPK_RECALL_DROP:-0.02}"
export MAX_TEACHER_TOP1_AGREEMENT_DROP="${MAX_TEACHER_TOP1_AGREEMENT_DROP:-0.05}"
export SUPPORT_SCORE_MODE="${SUPPORT_SCORE_MODE:-teacher_interaction}"
export BASELINE_TRANSFORMS="${BASELINE_TRANSFORMS:-}"
export TRANSFORM_BLOCK_SIZE="${TRANSFORM_BLOCK_SIZE:-4096}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export EXPERIMENT_LABEL="${EXPERIMENT_LABEL:-m600}"
export SEED="${SEED:-600}"
export RUN_NAME="${RUN_NAME:-smoke_${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-m600_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m600_${RUN_NAME}.md}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --variants "$VARIANTS"
    --active-dims "$ACTIVE_DIMS"
    --prefix "$PREFIX"
    --budget "$BUDGET"
    --selection-min-k "$SELECTION_MIN_K"
    --top-k "$TOP_K"
    --teacher-source "$TEACHER_SOURCE"
    --teacher-target-mode "$TEACHER_TARGET_MODE"
    --teacher-pool-k "$TEACHER_POOL_K"
    --teacher-temperature "$TEACHER_TEMPERATURE"
    --student-temperature "$STUDENT_TEMPERATURE"
    --random-negatives "$RANDOM_NEGATIVES"
    --negative-mode "$NEGATIVE_MODE"
    --hard-negative-pool-k "$HARD_NEGATIVE_POOL_K"
    --hard-negative-ratio "$HARD_NEGATIVE_RATIO"
    --train-query-fraction "$TRAIN_QUERY_FRACTION"
    --selector-query-fraction "$SELECTOR_QUERY_FRACTION"
    --max-train-groups "$MAX_TRAIN_GROUPS"
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --validation-fraction "$VALIDATION_FRACTION"
    --hidden-dims "$HIDDEN_DIMS"
    --residual-scale "$RESIDUAL_SCALE"
    --coordinate-gain-clip "$COORDINATE_GAIN_CLIP"
    --learning-rate "$LEARNING_RATE"
    --weight-decay "$WEIGHT_DECAY"
    --listwise-weight "$LISTWISE_WEIGHT"
    --score-weight "$SCORE_WEIGHT"
    --support-weight "$SUPPORT_WEIGHT"
    --max-support-loss "$MAX_SUPPORT_LOSS"
    --min-active-recall "$MIN_ACTIVE_RECALL"
    --rank-guard-k "$RANK_GUARD_K"
    --max-teacher-topk-recall-drop "$MAX_TEACHER_TOPK_RECALL_DROP"
    --max-teacher-top1-agreement-drop "$MAX_TEACHER_TOP1_AGREEMENT_DROP"
    --support-score-mode "$SUPPORT_SCORE_MODE"
    --baseline-transforms "$BASELINE_TRANSFORMS"
    --transform-block-size "$TRANSFORM_BLOCK_SIZE"
    --query-limit "$QUERY_LIMIT"
    --doc-limit "$DOC_LIMIT"
    --experiment-label "$EXPERIMENT_LABEL"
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
        python scripts/research_sae_m600_output_head_posting_compiler.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m600_output_head_posting_compiler.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
