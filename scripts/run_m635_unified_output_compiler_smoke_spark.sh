#!/usr/bin/env bash
set -euo pipefail

# M635/P1.9 smoke:
# frozen dense root rows -> output compiler -> dense-derived posting target.
# This intentionally excludes BM25, qrels-primary labels, alpha search, and
# frozen-row reranking.  It reuses the audited M549U official-root compiler
# implementation with M635 names and stricter active-locked defaults.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m635-p1p9-unified-output-compiler-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

if [[ -z "${SMOKE_TASKS:-}" ]]; then
    SMOKE_TASKS="FiQA2018"
    SMOKE_TASKS+=",SCIDOCS"
    SMOKE_TASKS+=",TRECCOVID"
    SMOKE_TASKS+=",ArguAna"
fi

export TASKS="${TASKS:-$SMOKE_TASKS}"
export COMPILER_MODE="${COMPILER_MODE:-active_locked_tail_power}"
export DEVICE="${DEVICE:-cuda}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export ACTIVE_TIE_TOLERANCE="${ACTIVE_TIE_TOLERANCE:-1.0e-6}"
export SUPPORT_PREFIX="${SUPPORT_PREFIX:-512}"
export TAIL_IDENTITY_DIMS="${TAIL_IDENTITY_DIMS:-768}"
export INIT_GAMMA="${INIT_GAMMA:-1.0}"
export LEARN_GAMMA="${LEARN_GAMMA:-1}"
export ACTIVE_LOCK_MARGIN="${ACTIVE_LOCK_MARGIN:-1.0e-8}"
export ACTIVE_BUCKET_COUNT="${ACTIVE_BUCKET_COUNT:-8}"
export BUCKET_SCALE_LIMIT="${BUCKET_SCALE_LIMIT:-0.2}"
export DELTA_HIDDEN_DIMS="${DELTA_HIDDEN_DIMS:-0}"
export DELTA_SCALE="${DELTA_SCALE:-0.1}"
export DROPOUT="${DROPOUT:-0.0}"
export MAX_DOC_ROWS_PER_TASK="${MAX_DOC_ROWS_PER_TASK:-8000}"
export EVAL_DOC_ROWS="${EVAL_DOC_ROWS:-1024}"
export EVAL_QUERY_ROWS="${EVAL_QUERY_ROWS:-128}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
export PROJECT_BATCH_SIZE="${PROJECT_BATCH_SIZE:-2048}"
export EPOCHS="${EPOCHS:-6}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-400}"
export LEARNING_RATE="${LEARNING_RATE:-0.02}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
export SUPPORT_COSINE_WEIGHT="${SUPPORT_COSINE_WEIGHT:-2.0}"
export SUPPORT_MSE_WEIGHT="${SUPPORT_MSE_WEIGHT:-0.5}"
export SOFT_SUPPORT_KL_WEIGHT="${SOFT_SUPPORT_KL_WEIGHT:-0.5}"
export ACTIVE_MAGNITUDE_WEIGHT="${ACTIVE_MAGNITUDE_WEIGHT:-1.0}"
export ACTIVE_MARGIN_WEIGHT="${ACTIVE_MARGIN_WEIGHT:-0.0}"
export ACTIVE_MARGIN="${ACTIVE_MARGIN:-0.0}"
export INACTIVE_WEIGHT="${INACTIVE_WEIGHT:-0.01}"
export ROOT_HEAD_PRESERVATION_WEIGHT="${ROOT_HEAD_PRESERVATION_WEIGHT:-0.0}"
export ROOT_HEAD_PRESERVATION_TOP_K_VALUES="${ROOT_HEAD_PRESERVATION_TOP_K_VALUES:-20,50}"
export DENSE_TAIL_FALSE_HEAD_WEIGHT="${DENSE_TAIL_FALSE_HEAD_WEIGHT:-0.0}"
export DENSE_TAIL_FALSE_HEAD_MARGIN="${DENSE_TAIL_FALSE_HEAD_MARGIN:-0.0}"
export SUPPORT_TEMPERATURE="${SUPPORT_TEMPERATURE:-0.01}"
export SELECTION_TOP_K="${SELECTION_TOP_K:-100}"
export TOP_K_VALUES="${TOP_K_VALUES:-10,50,100}"
export SEED="${SEED:-6351}"
export RUN_NAME="${RUN_NAME:-m635_p1p9_output_compiler_smoke_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-${RUN_NAME}.md}"
export CHECKPOINT_NAME="${CHECKPOINT_NAME:-${RUN_NAME}.compiler.pt}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --compiler-mode "$COMPILER_MODE"
    --device "$DEVICE"
    --active-dims "$ACTIVE_DIMS"
    --active-tie-tolerance "$ACTIVE_TIE_TOLERANCE"
    --support-prefix "$SUPPORT_PREFIX"
    --tail-identity-dims "$TAIL_IDENTITY_DIMS"
    --init-gamma "$INIT_GAMMA"
    --active-lock-margin "$ACTIVE_LOCK_MARGIN"
    --active-bucket-count "$ACTIVE_BUCKET_COUNT"
    --bucket-scale-limit "$BUCKET_SCALE_LIMIT"
    --delta-hidden-dims "$DELTA_HIDDEN_DIMS"
    --delta-scale "$DELTA_SCALE"
    --dropout "$DROPOUT"
    --max-doc-rows-per-task "$MAX_DOC_ROWS_PER_TASK"
    --eval-doc-rows "$EVAL_DOC_ROWS"
    --eval-query-rows "$EVAL_QUERY_ROWS"
    --train-batch-size "$TRAIN_BATCH_SIZE"
    --project-batch-size "$PROJECT_BATCH_SIZE"
    --epochs "$EPOCHS"
    --max-train-steps "$MAX_TRAIN_STEPS"
    --learning-rate "$LEARNING_RATE"
    --weight-decay "$WEIGHT_DECAY"
    --support-cosine-weight "$SUPPORT_COSINE_WEIGHT"
    --support-mse-weight "$SUPPORT_MSE_WEIGHT"
    --soft-support-kl-weight "$SOFT_SUPPORT_KL_WEIGHT"
    --active-magnitude-weight "$ACTIVE_MAGNITUDE_WEIGHT"
    --active-margin-weight "$ACTIVE_MARGIN_WEIGHT"
    --active-margin "$ACTIVE_MARGIN"
    --inactive-weight "$INACTIVE_WEIGHT"
    --root-head-preservation-weight "$ROOT_HEAD_PRESERVATION_WEIGHT"
    --root-head-preservation-top-k-values "$ROOT_HEAD_PRESERVATION_TOP_K_VALUES"
    --dense-tail-false-head-weight "$DENSE_TAIL_FALSE_HEAD_WEIGHT"
    --dense-tail-false-head-margin "$DENSE_TAIL_FALSE_HEAD_MARGIN"
    --support-temperature "$SUPPORT_TEMPERATURE"
    --selection-top-k "$SELECTION_TOP_K"
    --top-k-values "$TOP_K_VALUES"
    --seed "$SEED"
    --json-name "$JSON_NAME"
    --report-name "$REPORT_NAME"
    --checkpoint-name "$CHECKPOINT_NAME"
)

if [[ "$LEARN_GAMMA" == "1" ]]; then
    ARGS+=(--learn-gamma)
else
    ARGS+=(--no-learn-gamma)
fi

if [[ "$USE_DOCKER" == "1" ]]; then
    DOCKER_GPU_ARGS=()
    if [[ "$DEVICE" == cuda* ]]; then
        DOCKER_GPU_ARGS=(--gpus all)
    fi
    exec docker run --rm "${DOCKER_GPU_ARGS[@]}" --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m549u_official_root_compiler.py \
        "${ARGS[@]}"
fi

exec python3 scripts/research_sae_m549u_official_root_compiler.py "${ARGS[@]}"
