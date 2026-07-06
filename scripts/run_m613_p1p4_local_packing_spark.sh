#!/usr/bin/env bash
set -euo pipefail

# M613: P1.4 local packing compiler canary.
#
# This is a first-stage dense-only run. It keeps BM25/qrels out of training
# and replaces M612 coordinate-gain scoring with a local soft-packing compiler
# that learns which active coordinates to keep. Evaluation and publishing still
# use hard active-k postings through the existing M607/M608 path.

export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m613-p1p4-local-packing-v1}"
export EXPERIMENT_LABEL="${EXPERIMENT_LABEL:-m613}"
export SEED="${SEED:-6131}"
export RUN_NAME="${RUN_NAME:-m613_local_packing_active512_shared3_seed${SEED}}"

export TASKS="${TASKS:-nfcorpus,cqadupstack,webis-touche2020}"
export VARIANTS="${VARIANTS:-shared_local_soft_packing}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-512}"
export PREFIX="${PREFIX:-512}"
export TOP_K="${TOP_K:-1000}"
export TEACHER_POOL_K="${TEACHER_POOL_K:-1000}"

export HIDDEN_DIMS="${HIDDEN_DIMS:-512}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-0.0}"
export COORDINATE_GAIN_CLIP="${COORDINATE_GAIN_CLIP:-0.20}"
export PACKING_TEMPERATURE="${PACKING_TEMPERATURE:-0.08}"
export LEARNING_RATE="${LEARNING_RATE:-0.0001}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.00001}"

export LISTWISE_WEIGHT="${LISTWISE_WEIGHT:-1.0}"
export SCORE_WEIGHT="${SCORE_WEIGHT:-0.02}"
export BASELINE_SCORE_WEIGHT="${BASELINE_SCORE_WEIGHT:-10.0}"
export TOPK_MASS_WEIGHT="${TOPK_MASS_WEIGHT:-2.0}"
export TOPK_MASS_K="${TOPK_MASS_K:-100}"
export PAIRWISE_WEIGHT="${PAIRWISE_WEIGHT:-0.75}"
export PAIRWISE_WINNERS="${PAIRWISE_WINNERS:-256}"
export PAIRWISE_SCALE="${PAIRWISE_SCALE:-12.0}"
export SUPPORT_WEIGHT="${SUPPORT_WEIGHT:-3.0}"

export TRAIN_QUERY_FRACTION="${TRAIN_QUERY_FRACTION:-0.60}"
export SELECTOR_QUERY_FRACTION="${SELECTOR_QUERY_FRACTION:-0.20}"
export MAX_TRAIN_GROUPS="${MAX_TRAIN_GROUPS:-3072}"
export EPOCHS="${EPOCHS:-8}"
export BATCH_SIZE="${BATCH_SIZE:-10}"
export VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.20}"

export MAX_SUPPORT_LOSS="${MAX_SUPPORT_LOSS:-0.0008}"
export MIN_ACTIVE_RECALL="${MIN_ACTIVE_RECALL:-1.0}"
export RANK_GUARD_K="${RANK_GUARD_K:-100}"
export MAX_TEACHER_TOPK_RECALL_DROP="${MAX_TEACHER_TOPK_RECALL_DROP:-0.0}"
export MAX_TEACHER_TOP1_AGREEMENT_DROP="${MAX_TEACHER_TOP1_AGREEMENT_DROP:-0.0}"
export SELECTION_TOPK_MASS_WEIGHT="${SELECTION_TOPK_MASS_WEIGHT:-2.0}"
export SELECTION_PAIRWISE_WEIGHT="${SELECTION_PAIRWISE_WEIGHT:-0.75}"
export SELECTION_BASELINE_SCORE_WEIGHT="${SELECTION_BASELINE_SCORE_WEIGHT:-10.0}"

export JSON_NAME="${JSON_NAME:-${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-${RUN_NAME}.md}"

exec bash scripts/run_m607_p1p2_dense_equivalent_spark.sh
