#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/huoju/leask/m1000/psql_bm25s_sae_m1000}"
RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m322-candidate-pool-scorer-v1}"
DATASETS_ROOT="${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m1050-broad-atom-posting-terms-v1/all-test}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/home/huoju/leask/runs/ii42-m320-dense-assisted-posting-v1-seed1050-admission-prior005/m320_nfcorpus_scifact_seed1050_admission_prior005.pt}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
MODEL_ID="${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
DATASETS="${DATASETS:-nfcorpus scifact}"
SEED="${SEED:-1050}"
DEVICE="${DEVICE:-cuda}"
MAX_LENGTH="${MAX_LENGTH:-256}"
HIDDEN_BATCH_SIZE="${HIDDEN_BATCH_SIZE:-16}"
DOC_POST_ACTIVE_K="${DOC_POST_ACTIVE_K:-96}"
QUERY_POST_ACTIVE_K="${QUERY_POST_ACTIVE_K:-80}"
CANDIDATE_K="${CANDIDATE_K:-160}"
MAX_ATOM_DF_RATIOS="${MAX_ATOM_DF_RATIOS:-1.0 0.75 0.5 0.25}"
EPOCHS="${EPOCHS:-240}"
EVAL_EVERY="${EVAL_EVERY:-40}"
HIDDEN_DIM="${HIDDEN_DIM:-48}"
RESIDUAL_ALPHA="${RESIDUAL_ALPHA:-0.30}"
LEARNING_RATE="${LEARNING_RATE:-8.0e-4}"
HARD_NEGATIVES="${HARD_NEGATIVES:-48}"
HARD_NEGATIVES_PER_SOURCE="${HARD_NEGATIVES_PER_SOURCE:-0}"
TEACHER_RANKINGS_JSON="${TEACHER_RANKINGS_JSON:-}"
TEACHER_WEIGHT="${TEACHER_WEIGHT:-0.0}"
TEACHER_TEMPERATURE="${TEACHER_TEMPERATURE:-0.12}"
TEACHER_FALSE_POSITIVE_WEIGHT="${TEACHER_FALSE_POSITIVE_WEIGHT:-0.0}"
TEACHER_FALSE_POSITIVE_MARGIN="${TEACHER_FALSE_POSITIVE_MARGIN:-0.03}"
OUTPUT_NAME="${OUTPUT_NAME:-m322_candidate_pool_scorer_seed${SEED}.json}"
SURFACE_CACHE_DIR="${SURFACE_CACHE_DIR:-}"
CANDIDATE_CACHE_DIR="${CANDIDATE_CACHE_DIR:-}"

mkdir -p "${RUN_DIR}"

dataset_args=()
for dataset in ${DATASETS}; do
    dataset_args+=(--dataset "${dataset}")
done

df_args=()
for ratio in ${MAX_ATOM_DF_RATIOS}; do
    df_args+=(--max-atom-df-ratio "${ratio}")
done

cache_args=()
if [[ -n "${SURFACE_CACHE_DIR}" ]]; then
    cache_args+=(--surface-cache-dir "${SURFACE_CACHE_DIR}")
fi
if [[ -n "${CANDIDATE_CACHE_DIR}" ]]; then
    cache_args+=(--candidate-cache-dir "${CANDIDATE_CACHE_DIR}")
fi

teacher_args=()
if [[ -n "${TEACHER_RANKINGS_JSON}" ]]; then
    teacher_args+=(--teacher-rankings-json "${TEACHER_RANKINGS_JSON}")
fi

docker run --rm --gpus all --ipc=host \
    -e HF_HOME=/home/huoju/leask/hf-cache \
    -e HF_HUB_CACHE=/home/huoju/leask/hf-cache/hub \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -v /home/huoju/leask:/home/huoju/leask \
    -v /home/huoju/Work:/home/huoju/Work \
    -w "${REPO_DIR}" \
    "${IMAGE}" \
    bash -lc "
set -euo pipefail
python3 - <<'PY'
import importlib.util
import subprocess
import sys

missing = [
    pkg for pkg in ('transformers', 'safetensors')
    if importlib.util.find_spec(pkg) is None
]
if missing:
    subprocess.check_call([
        sys.executable,
        '-m',
        'pip',
        'install',
        '--quiet',
        *missing,
    ])
PY
export PYTHONPATH='${REPO_DIR}/scripts'
python3 scripts/research_sae_m322_candidate_pool_scorer.py \
    --datasets-root '${DATASETS_ROOT}' \
    ${dataset_args[*]} \
    --checkpoint-path '${CHECKPOINT_PATH}' \
    --output-json '${RUN_DIR}/${OUTPUT_NAME}' \
    --model-id '${MODEL_ID}' \
    --device '${DEVICE}' \
    --seed '${SEED}' \
    --max-length '${MAX_LENGTH}' \
    --hidden-batch-size '${HIDDEN_BATCH_SIZE}' \
    --doc-post-active-k '${DOC_POST_ACTIVE_K}' \
    --query-post-active-k '${QUERY_POST_ACTIVE_K}' \
    --candidate-k '${CANDIDATE_K}' \
    ${df_args[*]} \
    --epochs '${EPOCHS}' \
    --eval-every '${EVAL_EVERY}' \
    --hidden-dim '${HIDDEN_DIM}' \
    --residual-alpha '${RESIDUAL_ALPHA}' \
    --learning-rate '${LEARNING_RATE}' \
    ${teacher_args[*]} \
    --teacher-weight '${TEACHER_WEIGHT}' \
    --teacher-temperature '${TEACHER_TEMPERATURE}' \
    --teacher-false-positive-weight '${TEACHER_FALSE_POSITIVE_WEIGHT}' \
    --teacher-false-positive-margin '${TEACHER_FALSE_POSITIVE_MARGIN}' \
    --hard-negatives '${HARD_NEGATIVES}' \
    --hard-negatives-per-source '${HARD_NEGATIVES_PER_SOURCE}' \
    ${cache_args[*]} \
    --trust-remote-code
" >"${RUN_DIR}/${OUTPUT_NAME%.json}.log" 2>&1
