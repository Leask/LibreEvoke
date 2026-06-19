#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/huoju/leask/m1000/psql_bm25s_sae_m1000}"
RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m326-dense-teacher-scorer-v1}"
TEACHER_RANKINGS_JSON="${TEACHER_RANKINGS_JSON:-/home/huoju/leask/runs/ii42-m326-baselines/dense_teacher_seed1050_top300.json}"

export REPO_DIR
export RUN_DIR
export TEACHER_RANKINGS_JSON
export DATASETS_ROOT="${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m1050-broad-atom-posting-terms-v1/all-test}"
export CHECKPOINT_PATH="${CHECKPOINT_PATH:-/home/huoju/leask/runs/ii42-m320-dense-assisted-posting-v1-seed1050-admission-prior005/m320_nfcorpus_scifact_seed1050_admission_prior005.pt}"
export DATASETS="${DATASETS:-nfcorpus scifact fiqa}"
export SEED="${SEED:-1050}"
export DOC_POST_ACTIVE_K="${DOC_POST_ACTIVE_K:-96}"
export QUERY_POST_ACTIVE_K="${QUERY_POST_ACTIVE_K:-80}"
export CANDIDATE_K="${CANDIDATE_K:-160}"
export MAX_ATOM_DF_RATIOS="${MAX_ATOM_DF_RATIOS:-0.25 0.5}"
export EPOCHS="${EPOCHS:-80}"
export EVAL_EVERY="${EVAL_EVERY:-20}"
export HIDDEN_DIM="${HIDDEN_DIM:-64}"
export RESIDUAL_ALPHA="${RESIDUAL_ALPHA:-0.30}"
export LEARNING_RATE="${LEARNING_RATE:-8.0e-4}"
export HARD_NEGATIVES="${HARD_NEGATIVES:-48}"
export HARD_NEGATIVES_PER_SOURCE="${HARD_NEGATIVES_PER_SOURCE:-0}"
export TEACHER_WEIGHT="${TEACHER_WEIGHT:-0.25}"
export TEACHER_TEMPERATURE="${TEACHER_TEMPERATURE:-0.12}"
export TEACHER_FALSE_POSITIVE_WEIGHT="${TEACHER_FALSE_POSITIVE_WEIGHT:-0.0}"
export TEACHER_FALSE_POSITIVE_MARGIN="${TEACHER_FALSE_POSITIVE_MARGIN:-0.03}"
export SURFACE_CACHE_DIR="${SURFACE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m322-surface-cache}"
export CANDIDATE_CACHE_DIR="${CANDIDATE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m326-candidate-cache}"
export OUTPUT_NAME="${OUTPUT_NAME:-m326_teacher_scorer_seed${SEED}_tw${TEACHER_WEIGHT}.json}"

exec "${REPO_DIR}/scripts/run_m322_candidate_pool_scorer_spark.sh"
