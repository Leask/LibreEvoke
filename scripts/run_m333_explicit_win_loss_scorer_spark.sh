#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/huoju/leask/dev/ii42-m327-work}"
RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m333-explicit-win-loss-scorer-v1}"
DATASETS_ROOT="${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m180a-stagea-gate-latest-full-v1/all-test}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/home/huoju/leask/runs/ii42-m320-dense-assisted-posting-v1-seed1050-admission-prior005/m320_nfcorpus_scifact_seed1050_admission_prior005.pt}"
TEACHER_RANKINGS_JSON="${TEACHER_RANKINGS_JSON:-/home/huoju/leask/runs/ii42-m326-baselines/dense_teacher_seed1050_expansion5_top300.json}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
HOST_HOME_MOUNT="${HOST_HOME_MOUNT:-/home/huoju/leask}"
EXTRA_HOST_MOUNT="${EXTRA_HOST_MOUNT:-/home/huoju/Work}"
HF_CACHE_ROOT="${HF_CACHE_ROOT:-${HOST_HOME_MOUNT}/hf-cache}"

DATASETS="${DATASETS:-nfcorpus scifact fiqa arguana scidocs}"
SEED="${SEED:-1050}"
SPLIT_SEED="${SPLIT_SEED:-}"
DEVICE="${DEVICE:-cuda}"
MAX_LENGTH="${MAX_LENGTH:-256}"
HIDDEN_BATCH_SIZE="${HIDDEN_BATCH_SIZE:-16}"
DOC_POST_ACTIVE_K="${DOC_POST_ACTIVE_K:-96}"
QUERY_POST_ACTIVE_K="${QUERY_POST_ACTIVE_K:-80}"
CANDIDATE_K="${CANDIDATE_K:-160}"
MAX_ATOM_DF_RATIOS="${MAX_ATOM_DF_RATIOS:-0.25}"
UNIFIED_CANDIDATE_SCALES="${UNIFIED_CANDIDATE_SCALES:-0.25 0.5}"
TEACHER_CANDIDATE_K="${TEACHER_CANDIDATE_K:-0}"
TEACHER_CANDIDATE_SPLIT="${TEACHER_CANDIDATE_SPLIT:-none}"

EPOCHS="${EPOCHS:-80}"
EVAL_EVERY="${EVAL_EVERY:-10}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
RESIDUAL_ALPHA="${RESIDUAL_ALPHA:-0.30}"
LEARNING_RATE="${LEARNING_RATE:-8.0e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1.0e-3}"
TEMPERATURE="${TEMPERATURE:-0.22}"
PAIRWISE_WEIGHT="${PAIRWISE_WEIGHT:-0.75}"
LISTWISE_WEIGHT="${LISTWISE_WEIGHT:-0.35}"
BASE_DISTILL_WEIGHT="${BASE_DISTILL_WEIGHT:-0.08}"
TEACHER_WEIGHT="${TEACHER_WEIGHT:-0.10}"
TEACHER_TEMPERATURE="${TEACHER_TEMPERATURE:-0.12}"
TEACHER_FALSE_POSITIVE_WEIGHT="${TEACHER_FALSE_POSITIVE_WEIGHT:-0.50}"
TEACHER_FALSE_POSITIVE_MARGIN="${TEACHER_FALSE_POSITIVE_MARGIN:-0.03}"
BM25_POSITIVE_RESCUE_WEIGHT="${BM25_POSITIVE_RESCUE_WEIGHT:-0.10}"
BM25_POSITIVE_RESCUE_MARGIN="${BM25_POSITIVE_RESCUE_MARGIN:-0.03}"
BM25_POSITIVE_RESCUE_HARD_NEGATIVES="${BM25_POSITIVE_RESCUE_HARD_NEGATIVES:-24}"
EXPLICIT_ADMISSION_WEIGHT="${EXPLICIT_ADMISSION_WEIGHT:-0.25}"
EXPLICIT_ADMISSION_MARGIN="${EXPLICIT_ADMISSION_MARGIN:-0.04}"
EXPLICIT_ADMISSION_POSITIVE_CUTOFF="${EXPLICIT_ADMISSION_POSITIVE_CUTOFF:-20}"
EXPLICIT_ADMISSION_HARD_NEGATIVES_PER_FAMILY="${EXPLICIT_ADMISSION_HARD_NEGATIVES_PER_FAMILY:-12}"
BOUNDARY_WEIGHT="${BOUNDARY_WEIGHT:-0.50}"
BOUNDARY_CUTOFFS="${BOUNDARY_CUTOFFS:-10 20 100}"
BOUNDARY_NEGATIVES_PER_CUTOFF="${BOUNDARY_NEGATIVES_PER_CUTOFF:-16}"
BOUNDARY_MARGIN="${BOUNDARY_MARGIN:-0.03}"
MARGIN="${MARGIN:-0.05}"
HARD_NEGATIVES="${HARD_NEGATIVES:-48}"
HARD_NEGATIVES_PER_SOURCE="${HARD_NEGATIVES_PER_SOURCE:-8}"
SCORER_BATCH_SIZE="${SCORER_BATCH_SIZE:-1}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-3}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.0001}"

MODEL_ID="${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
SURFACE_CACHE_DIR="${SURFACE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m322-surface-cache}"
CANDIDATE_CACHE_DIR="${CANDIDATE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m332-natural-candidate-cache-v1}"
OUTPUT_NAME="${OUTPUT_NAME:-m333_explicit_win_loss_seed${SEED}.json}"

mkdir -p "${RUN_DIR}"

dataset_args=()
for dataset in ${DATASETS}; do
    dataset_args+=(--dataset "${dataset}")
done

df_args=()
for ratio in ${MAX_ATOM_DF_RATIOS}; do
    df_args+=(--max-atom-df-ratio "${ratio}")
done

unified_args=()
for scale in ${UNIFIED_CANDIDATE_SCALES}; do
    unified_args+=(--unified-candidate-scale "${scale}")
done

split_seed_args=()
if [[ -n "${SPLIT_SEED}" ]]; then
    split_seed_args+=(--split-seed "${SPLIT_SEED}")
fi

boundary_args=()
for cutoff in ${BOUNDARY_CUTOFFS}; do
    boundary_args+=(--boundary-cutoff "${cutoff}")
done

docker_volume_args=(
    -v "${HOST_HOME_MOUNT}:${HOST_HOME_MOUNT}"
)
if [[ -n "${EXTRA_HOST_MOUNT}" && -d "${EXTRA_HOST_MOUNT}" ]]; then
    docker_volume_args+=(-v "${EXTRA_HOST_MOUNT}:${EXTRA_HOST_MOUNT}")
fi

docker run --rm --gpus all --ipc=host \
    -e HF_HOME="${HF_CACHE_ROOT}" \
    -e HF_HUB_CACHE="${HF_CACHE_ROOT}/hub" \
    -e PYTHONDONTWRITEBYTECODE=1 \
    "${docker_volume_args[@]}" \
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
    ${split_seed_args[*]} \
    --max-length '${MAX_LENGTH}' \
    --hidden-batch-size '${HIDDEN_BATCH_SIZE}' \
    --doc-post-active-k '${DOC_POST_ACTIVE_K}' \
    --query-post-active-k '${QUERY_POST_ACTIVE_K}' \
    --candidate-k '${CANDIDATE_K}' \
    ${df_args[*]} \
    ${unified_args[*]} \
    --teacher-rankings-json '${TEACHER_RANKINGS_JSON}' \
    --teacher-candidate-k '${TEACHER_CANDIDATE_K}' \
    --teacher-candidate-split '${TEACHER_CANDIDATE_SPLIT}' \
    --epochs '${EPOCHS}' \
    --eval-every '${EVAL_EVERY}' \
    --hidden-dim '${HIDDEN_DIM}' \
    --residual-alpha '${RESIDUAL_ALPHA}' \
    --learning-rate '${LEARNING_RATE}' \
    --weight-decay '${WEIGHT_DECAY}' \
    --temperature '${TEMPERATURE}' \
    --pairwise-weight '${PAIRWISE_WEIGHT}' \
    --listwise-weight '${LISTWISE_WEIGHT}' \
    --base-distill-weight '${BASE_DISTILL_WEIGHT}' \
    --teacher-weight '${TEACHER_WEIGHT}' \
    --teacher-temperature '${TEACHER_TEMPERATURE}' \
    --teacher-false-positive-weight '${TEACHER_FALSE_POSITIVE_WEIGHT}' \
    --teacher-false-positive-margin '${TEACHER_FALSE_POSITIVE_MARGIN}' \
    --bm25-positive-rescue-weight '${BM25_POSITIVE_RESCUE_WEIGHT}' \
    --bm25-positive-rescue-margin '${BM25_POSITIVE_RESCUE_MARGIN}' \
    --bm25-positive-rescue-hard-negatives '${BM25_POSITIVE_RESCUE_HARD_NEGATIVES}' \
    --explicit-admission-weight '${EXPLICIT_ADMISSION_WEIGHT}' \
    --explicit-admission-margin '${EXPLICIT_ADMISSION_MARGIN}' \
    --explicit-admission-positive-cutoff '${EXPLICIT_ADMISSION_POSITIVE_CUTOFF}' \
    --explicit-admission-hard-negatives-per-family '${EXPLICIT_ADMISSION_HARD_NEGATIVES_PER_FAMILY}' \
    --boundary-weight '${BOUNDARY_WEIGHT}' \
    ${boundary_args[*]} \
    --boundary-negatives-per-cutoff '${BOUNDARY_NEGATIVES_PER_CUTOFF}' \
    --boundary-margin '${BOUNDARY_MARGIN}' \
    --margin '${MARGIN}' \
    --hard-negatives '${HARD_NEGATIVES}' \
    --hard-negatives-per-source '${HARD_NEGATIVES_PER_SOURCE}' \
    --scorer-batch-size '${SCORER_BATCH_SIZE}' \
    --early-stop-patience '${EARLY_STOP_PATIENCE}' \
    --early-stop-min-delta '${EARLY_STOP_MIN_DELTA}' \
    --surface-cache-dir '${SURFACE_CACHE_DIR}' \
    --candidate-cache-dir '${CANDIDATE_CACHE_DIR}' \
    --include-query-diagnostics \
    --max-query-diagnostic-examples 20 \
    --trust-remote-code
" >"${RUN_DIR}/${OUTPUT_NAME%.json}.log" 2>&1
