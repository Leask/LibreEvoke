#!/usr/bin/env bash
set -euo pipefail

export DATASETS="${DATASETS:-nfcorpus scifact}"
export DATASETS_ROOT="${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m342-core-quota-policy-smoke-v1}"
export OUTPUT_NAME="${OUTPUT_NAME:-m342_core_quota_policy_seed1050_split1050.json}"
export SEED="${SEED:-1050}"
export SPLIT_SEED="${SPLIT_SEED:-1050}"
export CANDIDATE_K="${CANDIDATE_K:-1000}"
export FEATURE_RANK_REFERENCE_K="${FEATURE_RANK_REFERENCE_K:-160}"
export FEATURE_CORE_K="${FEATURE_CORE_K:-160}"
export RANKING_POLICY="${RANKING_POLICY:-core_quota}"
export RANKING_CORE_QUOTA="${RANKING_CORE_QUOTA:-80}"
export EPOCHS="${EPOCHS:-30}"
export EVAL_EVERY="${EVAL_EVERY:-10}"
export CANDIDATE_CACHE_DIR="${CANDIDATE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m342-core-quota-policy-candidate-cache-v1}"

exec bash scripts/run_m334_interaction_feature_scorer_spark.sh
