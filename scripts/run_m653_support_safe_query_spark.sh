#!/usr/bin/env bash
set -euo pipefail

# M653/P1.17 smoke:
# deterministic support-safe query update feasibility probe.
# No BM25, learned gate, fixed alpha, ids, or post-hoc reranking.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m653-p1p17-support-safe-query-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

export TASKS="${TASKS:-FiQA2018,ArguAna}"
export DEVICE="${DEVICE:-cuda}"
export RUN_NAME="${RUN_NAME:-m653_support_safe_query_seed6531}"
export SEED="${SEED:-6531}"
export CANDIDATE_K="${CANDIDATE_K:-512}"
export EVAL_TOP_K="${EVAL_TOP_K:-1000}"
export BOUNDARY_TOP_K="${BOUNDARY_TOP_K:-100}"
export MAX_TRAIN_QUERIES_PER_TASK="${MAX_TRAIN_QUERIES_PER_TASK:-256}"
export MAX_DEV_QUERIES_PER_TASK="${MAX_DEV_QUERIES_PER_TASK:-96}"
export MAX_TEST_QUERIES_PER_TASK="${MAX_TEST_QUERIES_PER_TASK:-128}"
export SOLVE_STEPS="${SOLVE_STEPS:-60}"
export SOLVE_LR="${SOLVE_LR:-0.04}"
export MAX_DELTA_NORM="${MAX_DELTA_NORM:-0.35}"
export BOUNDARY_MARGIN="${BOUNDARY_MARGIN:-0.01}"
export PROTECTED_MARGIN="${PROTECTED_MARGIN:-0.0}"
export CROSS_WEIGHT="${CROSS_WEIGHT:-1.0}"
export PROTECTED_DROP_WEIGHT="${PROTECTED_DROP_WEIGHT:-5.0}"
export DELTA_L2_WEIGHT="${DELTA_L2_WEIGHT:-0.05}"
export REPLACEABLE_TAIL_WIDTH="${REPLACEABLE_TAIL_WIDTH:-32}"
export HARD_NEGATIVES="${HARD_NEGATIVES:-64}"
export ACCEPT_OVERLAP_DROP="${ACCEPT_OVERLAP_DROP:-0.0}"
export ACCEPT_MAP_DROP="${ACCEPT_MAP_DROP:-0.0}"
export ACCEPT_NDCG_DROP="${ACCEPT_NDCG_DROP:-0.0}"
export ACCEPT_MRR_DROP="${ACCEPT_MRR_DROP:-0.0}"
export PROJECT_BATCH_SIZE="${PROJECT_BATCH_SIZE:-2048}"

mkdir -p "$RUN_DIR"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$RUN_DIR"
    --report-root /workspace
    --tasks "$TASKS"
    --device "$DEVICE"
    --candidate-k "$CANDIDATE_K"
    --eval-top-k "$EVAL_TOP_K"
    --boundary-top-k "$BOUNDARY_TOP_K"
    --max-train-queries-per-task "$MAX_TRAIN_QUERIES_PER_TASK"
    --max-dev-queries-per-task "$MAX_DEV_QUERIES_PER_TASK"
    --max-test-queries-per-task "$MAX_TEST_QUERIES_PER_TASK"
    --solve-steps "$SOLVE_STEPS"
    --solve-lr "$SOLVE_LR"
    --max-delta-norm "$MAX_DELTA_NORM"
    --boundary-margin "$BOUNDARY_MARGIN"
    --protected-margin "$PROTECTED_MARGIN"
    --cross-weight "$CROSS_WEIGHT"
    --protected-drop-weight "$PROTECTED_DROP_WEIGHT"
    --delta-l2-weight "$DELTA_L2_WEIGHT"
    --replaceable-tail-width "$REPLACEABLE_TAIL_WIDTH"
    --hard-negatives "$HARD_NEGATIVES"
    --accept-overlap-drop "$ACCEPT_OVERLAP_DROP"
    --accept-map-drop "$ACCEPT_MAP_DROP"
    --accept-ndcg-drop "$ACCEPT_NDCG_DROP"
    --accept-mrr-drop "$ACCEPT_MRR_DROP"
    --project-batch-size "$PROJECT_BATCH_SIZE"
    --seed "$SEED"
    --run-name "$RUN_NAME"
)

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
        python scripts/probe_m653_support_safe_query_update.py \
        "${ARGS[@]}"
fi

exec python3 scripts/probe_m653_support_safe_query_update.py "${ARGS[@]}"
