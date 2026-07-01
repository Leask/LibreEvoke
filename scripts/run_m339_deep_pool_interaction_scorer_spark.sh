#!/usr/bin/env bash
set -euo pipefail

export DATASETS="${DATASETS:-nfcorpus scifact}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m339-deep-pool-interaction-smoke-v1}"
export OUTPUT_NAME="${OUTPUT_NAME:-m339_deep_pool_interaction_seed1050_split1050.json}"
export SEED="${SEED:-1050}"
export SPLIT_SEED="${SPLIT_SEED:-1050}"
export CANDIDATE_K="${CANDIDATE_K:-1000}"
export EPOCHS="${EPOCHS:-30}"
export EVAL_EVERY="${EVAL_EVERY:-10}"
export CANDIDATE_CACHE_DIR="${CANDIDATE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m339-deep-interaction-candidate-cache-v1}"

exec bash scripts/run_m334_interaction_feature_scorer_spark.sh
