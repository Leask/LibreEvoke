#!/usr/bin/env bash
set -euo pipefail

# M658 support-geometry compiler reset.
# This is a first-stage generated-posting probe.  It reuses the audited M549U
# official-root compiler trainer but adds a stricter M658 gate that rejects
# epoch-0 fallback and any hard support-geometry regression.

export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m658-support-geometry-compiler-reset-v1}"
export TASKS="${TASKS:-FiQA2018,SCIDOCS,TRECCOVID,ArguAna}"
export RUN_NAME="${RUN_NAME:-m658_support_geometry_smoke_seed${SEED:-6581}}"
export DEVICE="${DEVICE:-cpu}"
export USE_DOCKER="${USE_DOCKER:-1}"

export COMPILER_MODE="${COMPILER_MODE:-active_locked_bucket_delta}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export SUPPORT_PREFIX="${SUPPORT_PREFIX:-512}"
export TAIL_IDENTITY_DIMS="${TAIL_IDENTITY_DIMS:-768}"
export INIT_GAMMA="${INIT_GAMMA:-1.0}"
export LEARN_GAMMA="${LEARN_GAMMA:-1}"
export ACTIVE_LOCK_MARGIN="${ACTIVE_LOCK_MARGIN:-1.0e-8}"
export ACTIVE_BUCKET_COUNT="${ACTIVE_BUCKET_COUNT:-8}"
export BUCKET_SCALE_LIMIT="${BUCKET_SCALE_LIMIT:-0.05}"
export DELTA_HIDDEN_DIMS="${DELTA_HIDDEN_DIMS:-16}"
export DELTA_SCALE="${DELTA_SCALE:-0.005}"
export DROPOUT="${DROPOUT:-0.0}"

export MAX_DOC_ROWS_PER_TASK="${MAX_DOC_ROWS_PER_TASK:-3000}"
export EVAL_DOC_ROWS="${EVAL_DOC_ROWS:-512}"
export EVAL_QUERY_ROWS="${EVAL_QUERY_ROWS:-64}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
export PROJECT_BATCH_SIZE="${PROJECT_BATCH_SIZE:-1024}"
export EPOCHS="${EPOCHS:-4}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-250}"
export LEARNING_RATE="${LEARNING_RATE:-0.005}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"

export SUPPORT_COSINE_WEIGHT="${SUPPORT_COSINE_WEIGHT:-8.0}"
export SUPPORT_MSE_WEIGHT="${SUPPORT_MSE_WEIGHT:-2.0}"
export SOFT_SUPPORT_KL_WEIGHT="${SOFT_SUPPORT_KL_WEIGHT:-1.0}"
export ACTIVE_MAGNITUDE_WEIGHT="${ACTIVE_MAGNITUDE_WEIGHT:-4.0}"
export ROOT_HEAD_PRESERVATION_WEIGHT="${ROOT_HEAD_PRESERVATION_WEIGHT:-1.0}"
export ROOT_HEAD_PRESERVATION_TOP_K_VALUES="${ROOT_HEAD_PRESERVATION_TOP_K_VALUES:-20,50,100}"
export DENSE_TAIL_FALSE_HEAD_WEIGHT="${DENSE_TAIL_FALSE_HEAD_WEIGHT:-0.25}"
export DENSE_TAIL_FALSE_HEAD_MARGIN="${DENSE_TAIL_FALSE_HEAD_MARGIN:-0.0}"

export TOP_K_VALUES="${TOP_K_VALUES:-10,50,100}"
export SEED="${SEED:-6581}"
export JSON_NAME="${JSON_NAME:-${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-${RUN_NAME}.md}"
export CHECKPOINT_NAME="${CHECKPOINT_NAME:-${RUN_NAME}.compiler.pt}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export LOG_DIR="${LOG_DIR:-$RUN_DIR/logs}"
export LOG_PATH="${LOG_PATH:-$LOG_DIR/$RUN_NAME.log}"

mkdir -p "$LOG_DIR" "$OUTPUT_ROOT"

bash scripts/run_m635_unified_output_compiler_smoke_spark.sh \
    >"$LOG_PATH" 2>&1

python3 scripts/check_m658_support_geometry_reset.py \
    --input-json "$OUTPUT_ROOT/$JSON_NAME" \
    --output-json "$OUTPUT_ROOT/${RUN_NAME}_gate.json" \
    --report-path "$OUTPUT_ROOT/${RUN_NAME}_gate.md" \
    >>"$LOG_PATH" 2>&1

echo "M658 gate:"
cat "$OUTPUT_ROOT/${RUN_NAME}_gate.json"
