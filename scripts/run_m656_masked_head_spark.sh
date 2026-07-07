#!/usr/bin/env bash
set -euo pipefail

# M656 retrieval-constrained masked output-head trainer.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m656-masked-head-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

export TASKS="${TASKS:-FiQA2018,ArguAna}"
export RUN_NAME="${RUN_NAME:-m656_masked_head_seed6561}"
export SEED="${SEED:-6561}"
export DEVICE="${DEVICE:-cpu}"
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
export MASK_PROFILE_SPLITS="${MASK_PROFILE_SPLITS:-train,dev}"
export INPUT_SOURCE="${INPUT_SOURCE:-m549}"
export HIDDEN_DIMS="${HIDDEN_DIMS:-64}"
export MAX_DELTA="${MAX_DELTA:-0.03}"
export INIT_LOGIT_BIAS="${INIT_LOGIT_BIAS:--5.0}"
export EPOCHS="${EPOCHS:-8}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-480}"
export LEARNING_RATE="${LEARNING_RATE:-5.0e-3}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-1.0e-5}"
export CROSSING_WEIGHT="${CROSSING_WEIGHT:-1.0}"
export PROTECTED_DROP_WEIGHT_TRAIN="${PROTECTED_DROP_WEIGHT_TRAIN:-5.0}"
export PROTECTED_MSE_WEIGHT="${PROTECTED_MSE_WEIGHT:-0.5}"
export DELTA_L2_WEIGHT="${DELTA_L2_WEIGHT:-0.10}"
export ACTIVATION_L1_WEIGHT="${ACTIVATION_L1_WEIGHT:-0.02}"
export PAIRWISE_MARGIN="${PAIRWISE_MARGIN:-0.01}"
export PROTECTED_MARGIN="${PROTECTED_MARGIN:-0.0}"
export HARD_NEGATIVES="${HARD_NEGATIVES:-64}"
export PROJECT_BATCH_SIZE="${PROJECT_BATCH_SIZE:-256}"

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
    --mask-profile-splits "$MASK_PROFILE_SPLITS"
    --input-source "$INPUT_SOURCE"
    --hidden-dims "$HIDDEN_DIMS"
    --max-delta "$MAX_DELTA"
    --init-logit-bias "$INIT_LOGIT_BIAS"
    --epochs "$EPOCHS"
    --max-train-steps "$MAX_TRAIN_STEPS"
    --learning-rate "$LEARNING_RATE"
    --weight-decay "$WEIGHT_DECAY"
    --crossing-weight "$CROSSING_WEIGHT"
    --protected-drop-weight-train "$PROTECTED_DROP_WEIGHT_TRAIN"
    --protected-mse-weight "$PROTECTED_MSE_WEIGHT"
    --delta-l2-weight "$DELTA_L2_WEIGHT"
    --activation-l1-weight "$ACTIVATION_L1_WEIGHT"
    --pairwise-margin "$PAIRWISE_MARGIN"
    --protected-margin "$PROTECTED_MARGIN"
    --hard-negatives "$HARD_NEGATIVES"
    --project-batch-size "$PROJECT_BATCH_SIZE"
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
        python scripts/train_m656_retrieval_constrained_masked_head.py \
        "${ARGS[@]}"
fi

exec python3 scripts/train_m656_retrieval_constrained_masked_head.py \
    "${ARGS[@]}"
