#!/usr/bin/env bash
set -euo pipefail

export DATASETS="${DATASETS:-nfcorpus scifact fiqa arguana scidocs trec-covid cqadupstack webis-touche2020}"
export DATASETS_ROOT="${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m344-explicit-admission-broad8-v1}"
export OUTPUT_NAME="${OUTPUT_NAME:-m344_explicit_admission_broad8_seed1050_split1050.json}"
export SEED="${SEED:-1050}"
export SPLIT_SEED="${SPLIT_SEED:-1050}"
export CANDIDATE_K="${CANDIDATE_K:-1000}"
export FEATURE_RANK_REFERENCE_K="${FEATURE_RANK_REFERENCE_K:-160}"
export FEATURE_CORE_K="${FEATURE_CORE_K:-160}"
export RANKING_POLICY="${RANKING_POLICY:-score}"
export RANKING_CORE_QUOTA="${RANKING_CORE_QUOTA:-0}"
export EXPLICIT_ADMISSION_WEIGHT="${EXPLICIT_ADMISSION_WEIGHT:-0.60}"
export EXPLICIT_ADMISSION_MARGIN="${EXPLICIT_ADMISSION_MARGIN:-0.04}"
export EXPLICIT_ADMISSION_POSITIVE_CUTOFF="${EXPLICIT_ADMISSION_POSITIVE_CUTOFF:-20}"
export EXPLICIT_ADMISSION_HARD_NEGATIVES_PER_FAMILY="${EXPLICIT_ADMISSION_HARD_NEGATIVES_PER_FAMILY:-16}"
export EPOCHS="${EPOCHS:-40}"
export EVAL_EVERY="${EVAL_EVERY:-10}"
export CANDIDATE_CACHE_DIR="${CANDIDATE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m343-explicit-admission-candidate-cache-v1}"

exec bash scripts/run_m334_interaction_feature_scorer_spark.sh
