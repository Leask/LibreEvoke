#!/usr/bin/env bash
set -euo pipefail

# M664 dense+M549 boundary preserving missing-positive compiler.
# M663 showed strong Recall/MAP signal but failed dense overlap.  M664 protects
# both dense and M549 top100 boundaries while keeping the M661 missing-positive
# retrieval objective.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m664-dense-m549-boundary-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

if [[ -z "${SMOKE_TASKS:-}" ]]; then
    SMOKE_TASKS="FiQA2018"
    SMOKE_TASKS+=",SCIDOCS"
    SMOKE_TASKS+=",TRECCOVID"
    SMOKE_TASKS+=",ArguAna"
fi

DEFAULT_M658="/home/huoju/leask/runs/ii42-m658-support-geometry-compiler-reset-v1"
DEFAULT_M658+="/m658_support_geometry_smoke_seed6581"
DEFAULT_M658+="/m658_support_geometry_smoke_seed6581.compiler.pt"

export TASKS="${TASKS:-$SMOKE_TASKS}"
export DEVICE="${DEVICE:-cpu}"
export RUN_NAME="${RUN_NAME:-m664_dense_m549_boundary_seed${SEED:-6641}}"
export SEED="${SEED:-6641}"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-$DEFAULT_M658}"
export BASELINE_CHECKPOINT="${BASELINE_CHECKPOINT:-$INIT_CHECKPOINT}"

export COMPILER_MODE="${COMPILER_MODE:-active_locked_bucket_delta}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export ACTIVE_BUCKET_COUNT="${ACTIVE_BUCKET_COUNT:-8}"
export ACTIVE_LOCK_MARGIN="${ACTIVE_LOCK_MARGIN:-1.0e-8}"
export BUCKET_SCALE_LIMIT="${BUCKET_SCALE_LIMIT:-0.05}"
export DELTA_HIDDEN_DIMS="${DELTA_HIDDEN_DIMS:-16}"
export DELTA_SCALE="${DELTA_SCALE:-0.005}"
export INIT_GAMMA="${INIT_GAMMA:-1.0}"
export LEARN_GAMMA="${LEARN_GAMMA:-1}"
export SUPPORT_PREFIX="${SUPPORT_PREFIX:-512}"
export TAIL_IDENTITY_DIMS="${TAIL_IDENTITY_DIMS:-768}"

export CANDIDATE_K="${CANDIDATE_K:-384}"
export EVAL_TOP_K="${EVAL_TOP_K:-1000}"
export MAX_TRAIN_QUERIES_PER_TASK="${MAX_TRAIN_QUERIES_PER_TASK:-224}"
export MAX_DEV_QUERIES_PER_TASK="${MAX_DEV_QUERIES_PER_TASK:-96}"
export MAX_TEST_QUERIES_PER_TASK="${MAX_TEST_QUERIES_PER_TASK:-128}"
export EPOCHS="${EPOCHS:-3}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-220}"
export LEARNING_RATE="${LEARNING_RATE:-0.00035}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-1.0e-5}"
export FAITHFULNESS_WEIGHT="${FAITHFULNESS_WEIGHT:-2.0}"
export LISTWISE_WEIGHT="${LISTWISE_WEIGHT:-0.35}"
export PAIRWISE_WEIGHT="${PAIRWISE_WEIGHT:-0.15}"
export DELTA_L2_WEIGHT="${DELTA_L2_WEIGHT:-1.0e-3}"
export HARD_NEGATIVES="${HARD_NEGATIVES:-32}"
export TEMPERATURE="${TEMPERATURE:-0.05}"
export PAIRWISE_MARGIN="${PAIRWISE_MARGIN:-0.01}"
export SUPPORT_PRESERVATION_WEIGHT="${SUPPORT_PRESERVATION_WEIGHT:-0.60}"
export SUPPORT_PRESERVATION_CORE_K="${SUPPORT_PRESERVATION_CORE_K:-100}"
export SUPPORT_PRESERVATION_TOP_K="${SUPPORT_PRESERVATION_TOP_K:-100}"
export SUPPORT_PRESERVATION_MARGIN="${SUPPORT_PRESERVATION_MARGIN:-0.0}"
export RETRIEVAL_SAFE_SLACK_WINDOW="${RETRIEVAL_SAFE_SLACK_WINDOW:-96}"
export RETRIEVAL_SAFE_MIN_WEIGHT="${RETRIEVAL_SAFE_MIN_WEIGHT:-0.0}"
export RETRIEVAL_SAFE_RANK_MODE="${RETRIEVAL_SAFE_RANK_MODE:-missing_positive}"
export M549_BOUNDARY_PRESERVATION_WEIGHT="${M549_BOUNDARY_PRESERVATION_WEIGHT:-0.35}"
export M549_BOUNDARY_CORE_K="${M549_BOUNDARY_CORE_K:-100}"
export M549_BOUNDARY_TOP_K="${M549_BOUNDARY_TOP_K:-100}"
export M549_BOUNDARY_MARGIN="${M549_BOUNDARY_MARGIN:-0.0}"
export DENSE_BOUNDARY_PRESERVATION_WEIGHT="${DENSE_BOUNDARY_PRESERVATION_WEIGHT:-0.35}"
export DENSE_BOUNDARY_CORE_K="${DENSE_BOUNDARY_CORE_K:-100}"
export DENSE_BOUNDARY_TOP_K="${DENSE_BOUNDARY_TOP_K:-100}"
export DENSE_BOUNDARY_MARGIN="${DENSE_BOUNDARY_MARGIN:-0.0}"
export PROJECT_BATCH_SIZE="${PROJECT_BATCH_SIZE:-1024}"
export GEOMETRY_FLOOR_TOLERANCE="${GEOMETRY_FLOOR_TOLERANCE:-1.0e-6}"

export LOG_DIR="${LOG_DIR:-$RUN_DIR/logs}"
export LOG_PATH="${LOG_PATH:-$LOG_DIR/$RUN_NAME.log}"
mkdir -p "$RUN_DIR" "$LOG_DIR"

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
    --listwise-weight "$LISTWISE_WEIGHT"
    --pairwise-weight "$PAIRWISE_WEIGHT"
    --delta-l2-weight "$DELTA_L2_WEIGHT"
    --hard-negatives "$HARD_NEGATIVES"
    --temperature "$TEMPERATURE"
    --pairwise-margin "$PAIRWISE_MARGIN"
    --support-preservation-weight "$SUPPORT_PRESERVATION_WEIGHT"
    --support-preservation-core-k "$SUPPORT_PRESERVATION_CORE_K"
    --support-preservation-top-k "$SUPPORT_PRESERVATION_TOP_K"
    --support-preservation-margin "$SUPPORT_PRESERVATION_MARGIN"
    --retrieval-safe-slack-window "$RETRIEVAL_SAFE_SLACK_WINDOW"
    --retrieval-safe-min-weight "$RETRIEVAL_SAFE_MIN_WEIGHT"
    --retrieval-safe-rank-mode "$RETRIEVAL_SAFE_RANK_MODE"
    --m549-boundary-preservation-weight "$M549_BOUNDARY_PRESERVATION_WEIGHT"
    --m549-boundary-core-k "$M549_BOUNDARY_CORE_K"
    --m549-boundary-top-k "$M549_BOUNDARY_TOP_K"
    --m549-boundary-margin "$M549_BOUNDARY_MARGIN"
    --dense-boundary-preservation-weight "$DENSE_BOUNDARY_PRESERVATION_WEIGHT"
    --dense-boundary-core-k "$DENSE_BOUNDARY_CORE_K"
    --dense-boundary-top-k "$DENSE_BOUNDARY_TOP_K"
    --dense-boundary-margin "$DENSE_BOUNDARY_MARGIN"
    --project-batch-size "$PROJECT_BATCH_SIZE"
    --baseline-checkpoint "$BASELINE_CHECKPOINT"
    --init-checkpoint "$INIT_CHECKPOINT"
    --seed "$SEED"
    --run-name "$RUN_NAME"
)

if [[ "$LEARN_GAMMA" == "1" ]]; then
    ARGS+=(--learn-gamma)
else
    ARGS+=(--no-learn-gamma)
fi

run_train() {
    python scripts/train_m636_retrieval_constrained_compiler.py "${ARGS[@]}"
}

if [[ "$USE_DOCKER" == "1" ]]; then
    DOCKER_GPU_ARGS=()
    if [[ "$DEVICE" == cuda* ]]; then
        DOCKER_GPU_ARGS=(--gpus all)
    fi
    docker run --rm "${DOCKER_GPU_ARGS[@]}" --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/train_m636_retrieval_constrained_compiler.py \
        "${ARGS[@]}" >"$LOG_PATH" 2>&1
else
    run_train >"$LOG_PATH" 2>&1
fi

GEOMETRY_ARGS=(
    --shared-root "$SHARED_ROOT"
    --tasks "$TASKS"
    --baseline-checkpoint "$BASELINE_CHECKPOINT"
    --candidate-checkpoint "$RUN_DIR/$RUN_NAME/$RUN_NAME.compiler.pt"
    --output-json "$RUN_DIR/$RUN_NAME/${RUN_NAME}_geometry_gate.json"
    --report-path "$RUN_DIR/$RUN_NAME/${RUN_NAME}_geometry_gate.md"
    --device "$DEVICE"
    --floor-tolerance "$GEOMETRY_FLOOR_TOLERANCE"
    --project-batch-size "$PROJECT_BATCH_SIZE"
    --probe-name "M664 Dense+M549 Boundary"
    --schema-name "m664_dense_m549_boundary_geometry_gate_v1"
    --seed "$SEED"
)

if [[ "$USE_DOCKER" == "1" ]]; then
    DOCKER_GPU_ARGS=()
    if [[ "$DEVICE" == cuda* ]]; then
        DOCKER_GPU_ARGS=(--gpus all)
    fi
    docker run --rm "${DOCKER_GPU_ARGS[@]}" --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/check_m659_bounded_retrieval_geometry.py \
        "${GEOMETRY_ARGS[@]}" >>"$LOG_PATH" 2>&1
else
    python3 scripts/check_m659_bounded_retrieval_geometry.py \
        "${GEOMETRY_ARGS[@]}" >>"$LOG_PATH" 2>&1
fi

cat "$RUN_DIR/$RUN_NAME/${RUN_NAME}_geometry_gate.json"
