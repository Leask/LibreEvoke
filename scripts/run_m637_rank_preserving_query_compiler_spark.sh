#!/usr/bin/env bash
set -euo pipefail

# M637/P1.11 smoke:
# frozen document postings + query-side generated posting compiler.
# This excludes BM25, fixed alpha, dataset-specific thresholds, ids, and
# post-hoc reranking.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m637-p1p11-rank-preserving-query-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

if [[ -z "${SMOKE_TASKS:-}" ]]; then
    SMOKE_TASKS="FiQA2018"
    SMOKE_TASKS+=",ArguAna"
fi

export TASKS="${TASKS:-$SMOKE_TASKS}"
export DEVICE="${DEVICE:-cuda}"
export RUN_NAME="${RUN_NAME:-m637_p1p11_query_smoke_seed6371}"
export SEED="${SEED:-6371}"
export COMPILER_MODE="${COMPILER_MODE:-active_locked_bucket_delta}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export ACTIVE_BUCKET_COUNT="${ACTIVE_BUCKET_COUNT:-8}"
export ACTIVE_LOCK_MARGIN="${ACTIVE_LOCK_MARGIN:-1.0e-8}"
export BUCKET_SCALE_LIMIT="${BUCKET_SCALE_LIMIT:-0.10}"
export DELTA_HIDDEN_DIMS="${DELTA_HIDDEN_DIMS:-4}"
export DELTA_SCALE="${DELTA_SCALE:-0.01}"
export INIT_GAMMA="${INIT_GAMMA:-1.02562527}"
export LEARN_GAMMA="${LEARN_GAMMA:-1}"
export SUPPORT_PREFIX="${SUPPORT_PREFIX:-512}"
export TAIL_IDENTITY_DIMS="${TAIL_IDENTITY_DIMS:-768}"
export CANDIDATE_K="${CANDIDATE_K:-192}"
export EVAL_TOP_K="${EVAL_TOP_K:-1000}"
export MAX_TRAIN_QUERIES_PER_TASK="${MAX_TRAIN_QUERIES_PER_TASK:-96}"
export MAX_DEV_QUERIES_PER_TASK="${MAX_DEV_QUERIES_PER_TASK:-48}"
export MAX_TEST_QUERIES_PER_TASK="${MAX_TEST_QUERIES_PER_TASK:-64}"
export EPOCHS="${EPOCHS:-3}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-180}"
export LEARNING_RATE="${LEARNING_RATE:-0.002}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-1.0e-5}"
export FAITHFULNESS_WEIGHT="${FAITHFULNESS_WEIGHT:-0.50}"
export RETRIEVAL_WEIGHT="${RETRIEVAL_WEIGHT:-0.35}"
export DENSE_RANK_WEIGHT="${DENSE_RANK_WEIGHT:-1.0}"
export DENSE_MARGIN_WEIGHT="${DENSE_MARGIN_WEIGHT:-0.50}"
export RECALL_BOUNDARY_WEIGHT="${RECALL_BOUNDARY_WEIGHT:-0.0}"
export DELTA_L2_WEIGHT="${DELTA_L2_WEIGHT:-1.0e-4}"
export HARD_NEGATIVES="${HARD_NEGATIVES:-48}"
export TEMPERATURE="${TEMPERATURE:-0.05}"
export DENSE_TEMPERATURE="${DENSE_TEMPERATURE:-0.04}"
export PAIRWISE_MARGIN="${PAIRWISE_MARGIN:-0.02}"
export DENSE_MARGIN="${DENSE_MARGIN:-0.01}"
export DENSE_TOP_K="${DENSE_TOP_K:-64}"
export BOUNDARY_TOP_K="${BOUNDARY_TOP_K:-100}"
export PROJECT_BATCH_SIZE="${PROJECT_BATCH_SIZE:-2048}"

mkdir -p "$RUN_DIR"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$RUN_DIR"
    --report-root /workspace
    --tasks "$TASKS"
    --device "$DEVICE"
    --compiler-mode "$COMPILER_MODE"
    --active-dims "$ACTIVE_DIMS"
    --active-bucket-count "$ACTIVE_BUCKET_COUNT"
    --active-lock-margin "$ACTIVE_LOCK_MARGIN"
    --bucket-scale-limit "$BUCKET_SCALE_LIMIT"
    --delta-hidden-dims "$DELTA_HIDDEN_DIMS"
    --delta-scale "$DELTA_SCALE"
    --init-gamma "$INIT_GAMMA"
    --support-prefix "$SUPPORT_PREFIX"
    --tail-identity-dims "$TAIL_IDENTITY_DIMS"
    --candidate-k "$CANDIDATE_K"
    --eval-top-k "$EVAL_TOP_K"
    --max-train-queries-per-task "$MAX_TRAIN_QUERIES_PER_TASK"
    --max-dev-queries-per-task "$MAX_DEV_QUERIES_PER_TASK"
    --max-test-queries-per-task "$MAX_TEST_QUERIES_PER_TASK"
    --epochs "$EPOCHS"
    --max-train-steps "$MAX_TRAIN_STEPS"
    --learning-rate "$LEARNING_RATE"
    --weight-decay "$WEIGHT_DECAY"
    --faithfulness-weight "$FAITHFULNESS_WEIGHT"
    --retrieval-weight "$RETRIEVAL_WEIGHT"
    --dense-rank-weight "$DENSE_RANK_WEIGHT"
    --dense-margin-weight "$DENSE_MARGIN_WEIGHT"
    --recall-boundary-weight "$RECALL_BOUNDARY_WEIGHT"
    --delta-l2-weight "$DELTA_L2_WEIGHT"
    --hard-negatives "$HARD_NEGATIVES"
    --temperature "$TEMPERATURE"
    --dense-temperature "$DENSE_TEMPERATURE"
    --pairwise-margin "$PAIRWISE_MARGIN"
    --dense-margin "$DENSE_MARGIN"
    --dense-top-k "$DENSE_TOP_K"
    --boundary-top-k "$BOUNDARY_TOP_K"
    --project-batch-size "$PROJECT_BATCH_SIZE"
    --seed "$SEED"
    --run-name "$RUN_NAME"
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
        python scripts/train_m637_rank_preserving_query_compiler.py \
        "${ARGS[@]}"
fi

exec python3 scripts/train_m637_rank_preserving_query_compiler.py "${ARGS[@]}"
