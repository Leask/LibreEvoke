#!/usr/bin/env bash
set -euo pipefail

# M652/P1.16 smoke:
# multi-teacher query-side generated-posting canary.
# No BM25, fixed alpha, ids, learned gate, or post-hoc reranking.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m652-p1p16-multiteacher-query-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

export TASKS="${TASKS:-FiQA2018,ArguAna}"
export DEVICE="${DEVICE:-cuda}"
export RUN_NAME="${RUN_NAME:-m652_multiteacher_query_seed6521}"
export SEED="${SEED:-6521}"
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
export CANDIDATE_K="${CANDIDATE_K:-512}"
export EVAL_TOP_K="${EVAL_TOP_K:-1000}"
export BOUNDARY_TOP_K="${BOUNDARY_TOP_K:-100}"
export PAIR_REPLACEMENT_TAIL_WIDTH="${PAIR_REPLACEMENT_TAIL_WIDTH:-16}"
export PAIR_REPLACEMENT_WEIGHT="${PAIR_REPLACEMENT_WEIGHT:-4.0}"
export PRECISION_TAIL_WIDTH="${PRECISION_TAIL_WIDTH:-6}"
export PRECISION_AUXILIARY_WEIGHT="${PRECISION_AUXILIARY_WEIGHT:-0.75}"
export TAIL_ANCHOR_WIDTH="${TAIL_ANCHOR_WIDTH:-32}"
export TAIL_ANCHOR_WEIGHT="${TAIL_ANCHOR_WEIGHT:-0.55}"
export HEAD_ANCHOR_K="${HEAD_ANCHOR_K:-40}"
export HEAD_ANCHOR_WEIGHT="${HEAD_ANCHOR_WEIGHT:-0.25}"
export POSITIVE_ANCHOR_WEIGHT="${POSITIVE_ANCHOR_WEIGHT:-0.30}"
export ANCHOR_TEMPERATURE="${ANCHOR_TEMPERATURE:-0.06}"
export MAX_TRAIN_QUERIES_PER_TASK="${MAX_TRAIN_QUERIES_PER_TASK:-256}"
export MAX_DEV_QUERIES_PER_TASK="${MAX_DEV_QUERIES_PER_TASK:-96}"
export MAX_TEST_QUERIES_PER_TASK="${MAX_TEST_QUERIES_PER_TASK:-128}"
export EPOCHS="${EPOCHS:-4}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-320}"
export LEARNING_RATE="${LEARNING_RATE:-0.002}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-1.0e-5}"
export FAITHFULNESS_WEIGHT="${FAITHFULNESS_WEIGHT:-0.50}"
export RETRIEVAL_WEIGHT="${RETRIEVAL_WEIGHT:-0.25}"
export DENSE_RANK_WEIGHT="${DENSE_RANK_WEIGHT:-0.75}"
export DENSE_MARGIN_WEIGHT="${DENSE_MARGIN_WEIGHT:-0.35}"
export RECALL_BOUNDARY_WEIGHT="${RECALL_BOUNDARY_WEIGHT:-4.0}"
export DELTA_L2_WEIGHT="${DELTA_L2_WEIGHT:-1.0e-4}"
export HARD_NEGATIVES="${HARD_NEGATIVES:-64}"
export TEMPERATURE="${TEMPERATURE:-0.05}"
export DENSE_TEMPERATURE="${DENSE_TEMPERATURE:-0.04}"
export PAIRWISE_MARGIN="${PAIRWISE_MARGIN:-0.02}"
export DENSE_MARGIN="${DENSE_MARGIN:-0.01}"
export DENSE_TOP_K="${DENSE_TOP_K:-64}"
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
    --boundary-top-k "$BOUNDARY_TOP_K"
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
        -e PAIR_REPLACEMENT_TAIL_WIDTH="$PAIR_REPLACEMENT_TAIL_WIDTH" \
        -e PAIR_REPLACEMENT_WEIGHT="$PAIR_REPLACEMENT_WEIGHT" \
        -e PRECISION_TAIL_WIDTH="$PRECISION_TAIL_WIDTH" \
        -e PRECISION_AUXILIARY_WEIGHT="$PRECISION_AUXILIARY_WEIGHT" \
        -e TAIL_ANCHOR_WIDTH="$TAIL_ANCHOR_WIDTH" \
        -e TAIL_ANCHOR_WEIGHT="$TAIL_ANCHOR_WEIGHT" \
        -e HEAD_ANCHOR_K="$HEAD_ANCHOR_K" \
        -e HEAD_ANCHOR_WEIGHT="$HEAD_ANCHOR_WEIGHT" \
        -e POSITIVE_ANCHOR_WEIGHT="$POSITIVE_ANCHOR_WEIGHT" \
        -e ANCHOR_TEMPERATURE="$ANCHOR_TEMPERATURE" \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/train_m652_multiteacher_query_compiler.py \
        "${ARGS[@]}"
fi

exec python3 scripts/train_m652_multiteacher_query_compiler.py "${ARGS[@]}"
