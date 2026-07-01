#!/usr/bin/env bash
set -euo pipefail

export DATASETS="${DATASETS:-nfcorpus scifact}"
export DATASETS_ROOT="${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m341-core-rescue-interaction-smoke-v1}"
export OUTPUT_NAME="${OUTPUT_NAME:-m341_core_rescue_interaction_seed1050_split1050.json}"
export SEED="${SEED:-1050}"
export SPLIT_SEED="${SPLIT_SEED:-1050}"
export CANDIDATE_K="${CANDIDATE_K:-1000}"
export FEATURE_RANK_REFERENCE_K="${FEATURE_RANK_REFERENCE_K:-160}"
export FEATURE_CORE_K="${FEATURE_CORE_K:-160}"
export EPOCHS="${EPOCHS:-30}"
export EVAL_EVERY="${EVAL_EVERY:-10}"
export CANDIDATE_CACHE_DIR="${CANDIDATE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m341-core-rescue-interaction-candidate-cache-v1}"

exec bash scripts/run_m334_interaction_feature_scorer_spark.sh
