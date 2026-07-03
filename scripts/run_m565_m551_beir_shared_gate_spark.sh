#!/usr/bin/env bash
set -euo pipefail

# M565 is a broader BEIR shared-root gate for the promoted M551 configuration.
# It keeps the M551 training script unchanged and only adapts/validates the
# task root before running the known stable BM25-free baseline.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SOURCE_ROOT="${SOURCE_ROOT:-/home/huoju/leask/data/psql_bm25s_sae_beir15_shared}"
export ADAPTER_ROOT="${ADAPTER_ROOT:-/home/huoju/leask/runs/ii42-m565-m551-beir-shared-root-v1/_shared/tasks}"
export TASKS="${TASKS:-arguana,nfcorpus,fiqa,scidocs,scifact,trec-covid,webis-touche2020,cqadupstack}"
export RUN_ADAPTER="${RUN_ADAPTER:-1}"
export ADAPTER_FORCE="${ADAPTER_FORCE:-1}"

export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m565-m551-beir-shared-gate-v1}"
export SEED="${SEED:-551}"
export RUN_NAME="${RUN_NAME:-m565_m551_resid025_beir8_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-m551_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m551_${RUN_NAME}.md}"

export SHARED_ROOT="$ADAPTER_ROOT"
export VARIANTS="${VARIANTS:-shared_locked_support_residual}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export TEACHER_POOL_K="${TEACHER_POOL_K:-128}"
export TEACHER_TEMPERATURE="${TEACHER_TEMPERATURE:-0.025}"
export STUDENT_TEMPERATURE="${STUDENT_TEMPERATURE:-0.050}"
export RANDOM_NEGATIVES="${RANDOM_NEGATIVES:-128}"
export MAX_TRAIN_GROUPS="${MAX_TRAIN_GROUPS:-512}"
export EPOCHS="${EPOCHS:-4}"
export HIDDEN_DIMS="${HIDDEN_DIMS:-384}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-0.025}"
export LISTWISE_WEIGHT="${LISTWISE_WEIGHT:-1.0}"
export SCORE_WEIGHT="${SCORE_WEIGHT:-0.05}"
export SUPPORT_WEIGHT="${SUPPORT_WEIGHT:-0.5}"
export MAX_SUPPORT_LOSS="${MAX_SUPPORT_LOSS:-0.006}"
export MIN_ACTIVE_RECALL="${MIN_ACTIVE_RECALL:-0.995}"

if [[ "$RUN_ADAPTER" == "1" ]]; then
    ADAPTER_ARGS=(
        --source-root "$SOURCE_ROOT"
        --output-root "$ADAPTER_ROOT"
        --datasets "$TASKS"
    )
    if [[ "$ADAPTER_FORCE" == "1" ]]; then
        ADAPTER_ARGS+=(--force)
    fi
    python3 scripts/research_sae_m565_beir_shared_root_adapter.py \
        "${ADAPTER_ARGS[@]}"
fi

bash scripts/run_m551_dream_lite_posting_spark.sh
