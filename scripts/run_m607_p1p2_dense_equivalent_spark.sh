#!/usr/bin/env bash
set -euo pipefail

# M607-A: P1.2 first-stage dense-equivalent surface repair.
#
# This runner reuses the M551/M600 query-candidate training framework, but makes
# dense top-k membership/order the main objective.  It keeps BM25 and qrels out
# of training; qrels remain evaluation-only through the underlying script.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/ii42-m599-m551-beir15-shared15-root-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m607-p1p2-dense-equivalent-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

export TASKS="${TASKS:-nfcorpus,cqadupstack,webis-touche2020}"
export VARIANTS="${VARIANTS:-shared_locked_support_residual}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-256}"
export PREFIX="${PREFIX:-256}"
export BUDGET="${BUDGET:-0.08}"
export SELECTION_MIN_K="${SELECTION_MIN_K:-100}"
export TOP_K="${TOP_K:-1000}"
export TEACHER_SOURCE="${TEACHER_SOURCE:-exact_dense}"
export TEACHER_TARGET_MODE="${TEACHER_TARGET_MODE:-query_dense}"
export TEACHER_POOL_K="${TEACHER_POOL_K:-256}"
export TEACHER_TEMPERATURE="${TEACHER_TEMPERATURE:-0.035}"
export STUDENT_TEMPERATURE="${STUDENT_TEMPERATURE:-0.070}"
export RANDOM_NEGATIVES="${RANDOM_NEGATIVES:-256}"
export NEGATIVE_MODE="${NEGATIVE_MODE:-mixed}"
export HARD_NEGATIVE_POOL_K="${HARD_NEGATIVE_POOL_K:-1000}"
export HARD_NEGATIVE_RATIO="${HARD_NEGATIVE_RATIO:-0.5}"

export TRAIN_QUERY_FRACTION="${TRAIN_QUERY_FRACTION:-0.60}"
export SELECTOR_QUERY_FRACTION="${SELECTOR_QUERY_FRACTION:-0.20}"
export MAX_TRAIN_GROUPS="${MAX_TRAIN_GROUPS:-2048}"
export EPOCHS="${EPOCHS:-6}"
export BATCH_SIZE="${BATCH_SIZE:-12}"
export VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.20}"

export HIDDEN_DIMS="${HIDDEN_DIMS:-384}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-0.006}"
export COORDINATE_GAIN_CLIP="${COORDINATE_GAIN_CLIP:-0.0}"
export PACKING_TEMPERATURE="${PACKING_TEMPERATURE:-0.08}"
export LEARNING_RATE="${LEARNING_RATE:-0.0002}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.00001}"

export LISTWISE_WEIGHT="${LISTWISE_WEIGHT:-1.0}"
export SCORE_WEIGHT="${SCORE_WEIGHT:-0.05}"
export BASELINE_SCORE_WEIGHT="${BASELINE_SCORE_WEIGHT:-0.0}"
export TOPK_MASS_WEIGHT="${TOPK_MASS_WEIGHT:-2.0}"
export TOPK_MASS_K="${TOPK_MASS_K:-100}"
export TOPK_RECALL_WEIGHT="${TOPK_RECALL_WEIGHT:-0.0}"
export TOPK_RECALL_K="${TOPK_RECALL_K:-100}"
export TOPK_RECALL_SCALE="${TOPK_RECALL_SCALE:-10.0}"
export PAIRWISE_WEIGHT="${PAIRWISE_WEIGHT:-0.35}"
export PAIRWISE_WINNERS="${PAIRWISE_WINNERS:-100}"
export PAIRWISE_SCALE="${PAIRWISE_SCALE:-8.0}"
export SUPPORT_WEIGHT="${SUPPORT_WEIGHT:-2.0}"
export SUPPORT_SCORE_MODE="${SUPPORT_SCORE_MODE:-teacher_interaction}"
export SUPPORT_IMPORTANCE_POWER="${SUPPORT_IMPORTANCE_POWER:-1.0}"
export SUPPORT_IMPORTANCE_CLIP_MIN="${SUPPORT_IMPORTANCE_CLIP_MIN:-0.05}"
export SUPPORT_IMPORTANCE_CLIP_MAX="${SUPPORT_IMPORTANCE_CLIP_MAX:-20.0}"

export MAX_SUPPORT_LOSS="${MAX_SUPPORT_LOSS:-0.0008}"
export MIN_ACTIVE_RECALL="${MIN_ACTIVE_RECALL:-1.0}"
export RANK_GUARD_K="${RANK_GUARD_K:-100}"
export MIN_TEACHER_TOPK_RECALL="${MIN_TEACHER_TOPK_RECALL:-0.0}"
export MIN_TEACHER_TOP1_AGREEMENT="${MIN_TEACHER_TOP1_AGREEMENT:-0.0}"
export MAX_TEACHER_TOPK_RECALL_DROP="${MAX_TEACHER_TOPK_RECALL_DROP:-0.0}"
export MAX_TEACHER_TOP1_AGREEMENT_DROP="${MAX_TEACHER_TOP1_AGREEMENT_DROP:-0.0}"
export SELECTION_TOPK_MASS_WEIGHT="${SELECTION_TOPK_MASS_WEIGHT:-2.0}"
export SELECTION_TOPK_RECALL_WEIGHT="${SELECTION_TOPK_RECALL_WEIGHT:-0.0}"
export SELECTION_PAIRWISE_WEIGHT="${SELECTION_PAIRWISE_WEIGHT:-0.35}"
export SELECTION_BASELINE_SCORE_WEIGHT="${SELECTION_BASELINE_SCORE_WEIGHT:-0.0}"
export MIN_SELECTOR_QUERIES="${MIN_SELECTOR_QUERIES:-10}"

export BASELINE_TRANSFORMS="${BASELINE_TRANSFORMS:-}"
export TRANSFORM_BLOCK_SIZE="${TRANSFORM_BLOCK_SIZE:-4096}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export DOC_LIMIT="${DOC_LIMIT:-0}"

export EXPERIMENT_LABEL="${EXPERIMENT_LABEL:-m607a}"
export SEED="${SEED:-6071}"
export RUN_NAME="${RUN_NAME:-m607a_dense_topk_pairwise_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$OUTPUT_ROOT/checkpoints}"
export HOST_OUTPUT_ROOT="${HOST_OUTPUT_ROOT:-$OUTPUT_ROOT}"
export HOST_CHECKPOINT_ROOT="${HOST_CHECKPOINT_ROOT:-$CHECKPOINT_ROOT}"
export JSON_NAME="${JSON_NAME:-${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-${RUN_NAME}.md}"

mkdir -p "$HOST_OUTPUT_ROOT" "$HOST_CHECKPOINT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --checkpoint-root "$CHECKPOINT_ROOT"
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
    --packing-temperature "$PACKING_TEMPERATURE"
    --learning-rate "$LEARNING_RATE"
    --weight-decay "$WEIGHT_DECAY"
    --listwise-weight "$LISTWISE_WEIGHT"
    --score-weight "$SCORE_WEIGHT"
    --baseline-score-weight "$BASELINE_SCORE_WEIGHT"
    --topk-mass-weight "$TOPK_MASS_WEIGHT"
    --topk-mass-k "$TOPK_MASS_K"
    --topk-recall-weight "$TOPK_RECALL_WEIGHT"
    --topk-recall-k "$TOPK_RECALL_K"
    --topk-recall-scale "$TOPK_RECALL_SCALE"
    --pairwise-weight "$PAIRWISE_WEIGHT"
    --pairwise-winners "$PAIRWISE_WINNERS"
    --pairwise-scale "$PAIRWISE_SCALE"
    --support-weight "$SUPPORT_WEIGHT"
    --support-score-mode "$SUPPORT_SCORE_MODE"
    --support-importance-power "$SUPPORT_IMPORTANCE_POWER"
    --support-importance-clip-min "$SUPPORT_IMPORTANCE_CLIP_MIN"
    --support-importance-clip-max "$SUPPORT_IMPORTANCE_CLIP_MAX"
    --max-support-loss "$MAX_SUPPORT_LOSS"
    --min-active-recall "$MIN_ACTIVE_RECALL"
    --rank-guard-k "$RANK_GUARD_K"
    --min-teacher-topk-recall "$MIN_TEACHER_TOPK_RECALL"
    --min-teacher-top1-agreement "$MIN_TEACHER_TOP1_AGREEMENT"
    --max-teacher-topk-recall-drop "$MAX_TEACHER_TOPK_RECALL_DROP"
    --max-teacher-top1-agreement-drop "$MAX_TEACHER_TOP1_AGREEMENT_DROP"
    --selection-topk-mass-weight "$SELECTION_TOPK_MASS_WEIGHT"
    --selection-topk-recall-weight "$SELECTION_TOPK_RECALL_WEIGHT"
    --selection-pairwise-weight "$SELECTION_PAIRWISE_WEIGHT"
    --selection-baseline-score-weight "$SELECTION_BASELINE_SCORE_WEIGHT"
    --baseline-transforms "$BASELINE_TRANSFORMS"
    --transform-block-size "$TRANSFORM_BLOCK_SIZE"
    --query-limit "$QUERY_LIMIT"
    --doc-limit "$DOC_LIMIT"
    --experiment-label "$EXPERIMENT_LABEL"
    --emit-overlap-guarded-source
    --overlap-gate-min-delta 0.0
    --selector-overlap-gate-k 100
    --selector-extra-overlap-gates 20:0.0,200:0.0
    --selector-gate-mode all
    --require-selector-coverage
    --selector-coverage-gate-k 100
    --selector-coverage-min-delta 0.0
    --require-selector-utility
    --selector-utility-gate-k 100
    --selector-utility-pool-k 200
    --selector-utility-min-delta 0.0
    --min-selector-queries "$MIN_SELECTOR_QUERIES"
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
        -v "$HOST_OUTPUT_ROOT":"$OUTPUT_ROOT" \
        -v "$HOST_CHECKPOINT_ROOT":"$CHECKPOINT_ROOT" \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m551_dream_lite_posting.py \
        "${ARGS[@]}" \
        2>&1 | tee "$HOST_OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

mkdir -p "$OUTPUT_ROOT" "$CHECKPOINT_ROOT"

python3 scripts/research_sae_m551_dream_lite_posting.py \
    "${ARGS[@]}" \
    2>&1 | tee "$HOST_OUTPUT_ROOT/${RUN_NAME}.log"
