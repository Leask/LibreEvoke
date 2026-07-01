#!/usr/bin/env bash
set -euo pipefail

export DATASETS="${DATASETS:-nfcorpus scifact fiqa arguana scidocs trec-covid cqadupstack webis-touche2020}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m335-interaction-feature-broad8-v1}"
export OUTPUT_NAME="${OUTPUT_NAME:-m335_interaction_feature_broad8_seed1050_split1050.json}"
export SEED="${SEED:-1050}"
export SPLIT_SEED="${SPLIT_SEED:-1050}"
export EPOCHS="${EPOCHS:-40}"
export EVAL_EVERY="${EVAL_EVERY:-10}"
export CANDIDATE_CACHE_DIR="${CANDIDATE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m334-interaction-candidate-cache-v1}"

exec bash scripts/run_m334_interaction_feature_scorer_spark.sh
