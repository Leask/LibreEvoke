#!/usr/bin/env bash
set -euo pipefail

# M655 masked-coordinate probe:
# freeze train/dev coordinate mask, then test global and fixed-mask oracle
# transfer on held-out rows.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m655-masked-coordinate-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

export TASKS="${TASKS:-FiQA2018,ArguAna}"
export RUN_NAME="${RUN_NAME:-m655_masked_coordinate_min2_tiny_seed6551}"
export SEED="${SEED:-6551}"
export CANDIDATE_K="${CANDIDATE_K:-512}"
export EVAL_TOP_K="${EVAL_TOP_K:-1000}"
export BOUNDARY_TOP_K="${BOUNDARY_TOP_K:-100}"
export MAX_TRAIN_QUERIES_PER_TASK="${MAX_TRAIN_QUERIES_PER_TASK:-256}"
export MAX_DEV_QUERIES_PER_TASK="${MAX_DEV_QUERIES_PER_TASK:-96}"
export MAX_TEST_QUERIES_PER_TASK="${MAX_TEST_QUERIES_PER_TASK:-128}"
export REPLACEABLE_TAIL_WIDTH="${REPLACEABLE_TAIL_WIDTH:-32}"
export OUTSIDE_RISK_WIDTH="${OUTSIDE_RISK_WIDTH:-128}"
export MAX_PROBE_DIMS="${MAX_PROBE_DIMS:-24}"
export PROBE_SCALES="${PROBE_SCALES:-0.005,0.01,0.02,0.05,0.10}"
export MIN_UNIT_GAIN="${MIN_UNIT_GAIN:-1.0e-5}"
export MAX_PROTECTED_DROP="${MAX_PROTECTED_DROP:-1.0e-8}"
export MAX_INTRUDER_RISK="${MAX_INTRUDER_RISK:-1.0e-4}"
export PROTECTED_DROP_WEIGHT="${PROTECTED_DROP_WEIGHT:-2.0}"
export INTRUDER_RISK_WEIGHT="${INTRUDER_RISK_WEIGHT:-1.0}"
export ACCEPT_OVERLAP_DROP="${ACCEPT_OVERLAP_DROP:-0.0}"
export ACCEPT_MAP_DROP="${ACCEPT_MAP_DROP:-0.0}"
export ACCEPT_NDCG_DROP="${ACCEPT_NDCG_DROP:-0.0}"
export ACCEPT_MRR_DROP="${ACCEPT_MRR_DROP:-0.0}"
export MASK_DIMS="${MASK_DIMS:-24}"
export MIN_MASK_COUNT="${MIN_MASK_COUNT:-2}"
export GLOBAL_SCALE="${GLOBAL_SCALE:-0.001}"
export GLOBAL_SCALE_CAP="${GLOBAL_SCALE_CAP:-0.002}"

mkdir -p "$RUN_DIR"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$RUN_DIR"
    --report-root /workspace
    --tasks "$TASKS"
    --candidate-k "$CANDIDATE_K"
    --eval-top-k "$EVAL_TOP_K"
    --boundary-top-k "$BOUNDARY_TOP_K"
    --max-train-queries-per-task "$MAX_TRAIN_QUERIES_PER_TASK"
    --max-dev-queries-per-task "$MAX_DEV_QUERIES_PER_TASK"
    --max-test-queries-per-task "$MAX_TEST_QUERIES_PER_TASK"
    --replaceable-tail-width "$REPLACEABLE_TAIL_WIDTH"
    --outside-risk-width "$OUTSIDE_RISK_WIDTH"
    --max-probe-dims "$MAX_PROBE_DIMS"
    --probe-scales "$PROBE_SCALES"
    --min-unit-gain "$MIN_UNIT_GAIN"
    --max-protected-drop "$MAX_PROTECTED_DROP"
    --max-intruder-risk "$MAX_INTRUDER_RISK"
    --protected-drop-weight "$PROTECTED_DROP_WEIGHT"
    --intruder-risk-weight "$INTRUDER_RISK_WEIGHT"
    --accept-overlap-drop "$ACCEPT_OVERLAP_DROP"
    --accept-map-drop "$ACCEPT_MAP_DROP"
    --accept-ndcg-drop "$ACCEPT_NDCG_DROP"
    --accept-mrr-drop "$ACCEPT_MRR_DROP"
    --mask-dims "$MASK_DIMS"
    --min-mask-count "$MIN_MASK_COUNT"
    --global-scale "$GLOBAL_SCALE"
    --global-scale-cap "$GLOBAL_SCALE_CAP"
    --seed "$SEED"
    --run-name "$RUN_NAME"
)

if [[ "$USE_DOCKER" == "1" ]]; then
    exec docker run --rm --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/probe_m655_masked_coordinate_compiler.py \
        "${ARGS[@]}"
fi

exec python3 scripts/probe_m655_masked_coordinate_compiler.py "${ARGS[@]}"
