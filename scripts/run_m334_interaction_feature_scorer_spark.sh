#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/huoju/leask/dev/ii42-m327-work}"
RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m334-interaction-feature-scorer-v1}"
HOST_RUN_DIR="${HOST_RUN_DIR:-${RUN_DIR}}"
DATASETS_ROOT="${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m180a-stagea-gate-latest-full-v1/all-test}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/home/huoju/leask/runs/ii42-m320-dense-assisted-posting-v1-seed1050-admission-prior005/m320_nfcorpus_scifact_seed1050_admission_prior005.pt}"
TEACHER_RANKINGS_JSON="${TEACHER_RANKINGS_JSON:-/home/huoju/leask/runs/ii42-m326-baselines/dense_teacher_seed1050_expansion5_top300.json}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
HOST_HOME_MOUNT="${HOST_HOME_MOUNT:-/home/huoju/leask}"
CONTAINER_HOME_MOUNT="${CONTAINER_HOME_MOUNT:-${HOST_HOME_MOUNT}}"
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
FEATURE_RANK_REFERENCE_K="${FEATURE_RANK_REFERENCE_K:-0}"
FEATURE_CORE_K="${FEATURE_CORE_K:-0}"
RANKING_POLICY="${RANKING_POLICY:-score}"
RANKING_CORE_QUOTA="${RANKING_CORE_QUOTA:-0}"
MAX_ATOM_DF_RATIOS="${MAX_ATOM_DF_RATIOS:-0.25}"
UNIFIED_CANDIDATE_SCALES="${UNIFIED_CANDIDATE_SCALES:-0.25 0.5}"
TEACHER_CANDIDATE_K="${TEACHER_CANDIDATE_K:-0}"
TEACHER_CANDIDATE_SPLIT="${TEACHER_CANDIDATE_SPLIT:-none}"
PREPARE_CACHE_ONLY="${PREPARE_CACHE_ONLY:-0}"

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
EXPLICIT_ADMISSION_WEIGHT="${EXPLICIT_ADMISSION_WEIGHT:-0.0}"
EXPLICIT_ADMISSION_MARGIN="${EXPLICIT_ADMISSION_MARGIN:-0.03}"
EXPLICIT_ADMISSION_POSITIVE_CUTOFF="${EXPLICIT_ADMISSION_POSITIVE_CUTOFF:-20}"
EXPLICIT_ADMISSION_HARD_NEGATIVES_PER_FAMILY="${EXPLICIT_ADMISSION_HARD_NEGATIVES_PER_FAMILY:-12}"
BOUNDARY_WEIGHT="${BOUNDARY_WEIGHT:-0.50}"
BOUNDARY_CUTOFFS="${BOUNDARY_CUTOFFS:-10 20 100}"
BOUNDARY_NEGATIVES_PER_CUTOFF="${BOUNDARY_NEGATIVES_PER_CUTOFF:-16}"
BOUNDARY_MARGIN="${BOUNDARY_MARGIN:-0.03}"
RANK_DISCOUNT_ADMISSION_WEIGHT="${RANK_DISCOUNT_ADMISSION_WEIGHT:-0.0}"
RANK_DISCOUNT_ADMISSION_CUTOFF="${RANK_DISCOUNT_ADMISSION_CUTOFF:-100}"
RANK_DISCOUNT_ADMISSION_MARGIN="${RANK_DISCOUNT_ADMISSION_MARGIN:-0.03}"
RANK_DISCOUNT_ADMISSION_NEGATIVES="${RANK_DISCOUNT_ADMISSION_NEGATIVES:-32}"
LAMBDA_RANK_WEIGHT="${LAMBDA_RANK_WEIGHT:-0.0}"
LAMBDA_RANK_CUTOFF="${LAMBDA_RANK_CUTOFF:-100}"
LAMBDA_RANK_NEGATIVES="${LAMBDA_RANK_NEGATIVES:-64}"
LAMBDA_RANK_MARGIN="${LAMBDA_RANK_MARGIN:-0.03}"
POSTHOC_ANCHOR_ALPHA="${POSTHOC_ANCHOR_ALPHA:-}"
POSTHOC_ANCHOR_POLICY="${POSTHOC_ANCHOR_POLICY:-}"
POSTHOC_ANCHOR_POLICY_LOW_ALPHA="${POSTHOC_ANCHOR_POLICY_LOW_ALPHA:-0.03}"
POSTHOC_ANCHOR_POLICY_HIGH_ALPHA="${POSTHOC_ANCHOR_POLICY_HIGH_ALPHA:-0.18}"
POSTHOC_LEARNED_ANCHOR_POLICY="${POSTHOC_LEARNED_ANCHOR_POLICY:-}"
POSTHOC_LEARNED_ANCHOR_LOW_ALPHA="${POSTHOC_LEARNED_ANCHOR_LOW_ALPHA:-0.03}"
POSTHOC_LEARNED_ANCHOR_HIGH_ALPHA="${POSTHOC_LEARNED_ANCHOR_HIGH_ALPHA:-0.18}"
POSTHOC_LEARNED_ANCHOR_MIN_DELTA="${POSTHOC_LEARNED_ANCHOR_MIN_DELTA:-0.0}"
POSTHOC_LEARNED_ANCHOR_THRESHOLD="${POSTHOC_LEARNED_ANCHOR_THRESHOLD:-}"
POSTHOC_LEARNED_ANCHOR_EPOCHS="${POSTHOC_LEARNED_ANCHOR_EPOCHS:-250}"
POSTHOC_LEARNED_ANCHOR_LR="${POSTHOC_LEARNED_ANCHOR_LR:-0.05}"
POSTHOC_LEARNED_ANCHOR_L2="${POSTHOC_LEARNED_ANCHOR_L2:-1.0e-3}"
MARGIN="${MARGIN:-0.05}"
HARD_NEGATIVES="${HARD_NEGATIVES:-48}"
HARD_NEGATIVES_PER_SOURCE="${HARD_NEGATIVES_PER_SOURCE:-8}"
SCORER_BATCH_SIZE="${SCORER_BATCH_SIZE:-1}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-3}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.0001}"

MODEL_ID="${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
SURFACE_CACHE_DIR="${SURFACE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m322-surface-cache}"
CANDIDATE_CACHE_DIR="${CANDIDATE_CACHE_DIR:-/home/huoju/leask/runs/ii42-m334-interaction-candidate-cache-v1}"
COMPACT_CANDIDATE_SCORE_MAPS="${COMPACT_CANDIDATE_SCORE_MAPS:-0}"
CACHE_ACTIVE_QUERY_ROWS_ONLY="${CACHE_ACTIVE_QUERY_ROWS_ONLY:-0}"
COMPACT_SCORE_WORKERS="${COMPACT_SCORE_WORKERS:-1}"
OUTPUT_NAME="${OUTPUT_NAME:-m334_interaction_feature_seed${SEED}.json}"

mkdir -p "${HOST_RUN_DIR}"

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

cache_only_args=()
if [[ "${PREPARE_CACHE_ONLY}" == "1" ]]; then
    cache_only_args+=(--prepare-cache-only)
fi

compact_score_args=()
if [[ "${COMPACT_CANDIDATE_SCORE_MAPS}" == "1" ]]; then
    compact_score_args+=(--compact-candidate-score-maps)
fi

active_query_cache_args=()
if [[ "${CACHE_ACTIVE_QUERY_ROWS_ONLY}" == "1" ]]; then
    active_query_cache_args+=(--cache-active-query-rows-only)
fi

compact_worker_args=()
if [[ "${COMPACT_SCORE_WORKERS}" != "1" ]]; then
    compact_worker_args+=(--compact-score-workers "${COMPACT_SCORE_WORKERS}")
fi

rank_reference_args=()
if [[ "${FEATURE_RANK_REFERENCE_K}" != "0" ]]; then
    rank_reference_args+=(
        --feature-rank-reference-k "${FEATURE_RANK_REFERENCE_K}"
    )
fi

core_feature_args=()
if [[ "${FEATURE_CORE_K}" != "0" ]]; then
    core_feature_args+=(--feature-core-k "${FEATURE_CORE_K}")
fi

ranking_policy_args=()
if [[ "${RANKING_POLICY}" != "score" ]]; then
    ranking_policy_args+=(
        --ranking-policy "${RANKING_POLICY}"
        --ranking-core-quota "${RANKING_CORE_QUOTA}"
    )
fi

posthoc_anchor_args=()
for alpha in ${POSTHOC_ANCHOR_ALPHA}; do
    posthoc_anchor_args+=(--posthoc-anchor-alpha "${alpha}")
done
for policy in ${POSTHOC_ANCHOR_POLICY}; do
    posthoc_anchor_args+=(
        --posthoc-anchor-policy "${policy}"
        --posthoc-anchor-policy-low-alpha "${POSTHOC_ANCHOR_POLICY_LOW_ALPHA}"
        --posthoc-anchor-policy-high-alpha "${POSTHOC_ANCHOR_POLICY_HIGH_ALPHA}"
    )
done
for policy in ${POSTHOC_LEARNED_ANCHOR_POLICY}; do
    posthoc_anchor_args+=(
        --posthoc-learned-anchor-policy "${policy}"
        --posthoc-learned-anchor-low-alpha "${POSTHOC_LEARNED_ANCHOR_LOW_ALPHA}"
        --posthoc-learned-anchor-high-alpha "${POSTHOC_LEARNED_ANCHOR_HIGH_ALPHA}"
        --posthoc-learned-anchor-min-delta "${POSTHOC_LEARNED_ANCHOR_MIN_DELTA}"
        --posthoc-learned-anchor-epochs "${POSTHOC_LEARNED_ANCHOR_EPOCHS}"
        --posthoc-learned-anchor-lr "${POSTHOC_LEARNED_ANCHOR_LR}"
        --posthoc-learned-anchor-l2 "${POSTHOC_LEARNED_ANCHOR_L2}"
    )
    for threshold in ${POSTHOC_LEARNED_ANCHOR_THRESHOLD}; do
        posthoc_anchor_args+=(
            --posthoc-learned-anchor-threshold "${threshold}"
        )
    done
done

boundary_args=()
for cutoff in ${BOUNDARY_CUTOFFS}; do
    boundary_args+=(--boundary-cutoff "${cutoff}")
done

docker_volume_args=(
    -v "${HOST_HOME_MOUNT}:${CONTAINER_HOME_MOUNT}"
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
    ${rank_reference_args[*]} \
    ${core_feature_args[*]} \
    ${ranking_policy_args[*]} \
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
    --rank-discount-admission-weight '${RANK_DISCOUNT_ADMISSION_WEIGHT}' \
    --rank-discount-admission-cutoff '${RANK_DISCOUNT_ADMISSION_CUTOFF}' \
    --rank-discount-admission-margin '${RANK_DISCOUNT_ADMISSION_MARGIN}' \
    --rank-discount-admission-negatives '${RANK_DISCOUNT_ADMISSION_NEGATIVES}' \
    --lambda-rank-weight '${LAMBDA_RANK_WEIGHT}' \
    --lambda-rank-cutoff '${LAMBDA_RANK_CUTOFF}' \
    --lambda-rank-negatives '${LAMBDA_RANK_NEGATIVES}' \
    --lambda-rank-margin '${LAMBDA_RANK_MARGIN}' \
    ${posthoc_anchor_args[*]} \
    --margin '${MARGIN}' \
    --hard-negatives '${HARD_NEGATIVES}' \
    --hard-negatives-per-source '${HARD_NEGATIVES_PER_SOURCE}' \
    --scorer-batch-size '${SCORER_BATCH_SIZE}' \
    --early-stop-patience '${EARLY_STOP_PATIENCE}' \
    --early-stop-min-delta '${EARLY_STOP_MIN_DELTA}' \
    --surface-cache-dir '${SURFACE_CACHE_DIR}' \
    --candidate-cache-dir '${CANDIDATE_CACHE_DIR}' \
    ${compact_score_args[*]} \
    ${active_query_cache_args[*]} \
    ${compact_worker_args[*]} \
    ${cache_only_args[*]} \
    --include-query-diagnostics \
    --max-query-diagnostic-examples 20 \
    --trust-remote-code
" >"${HOST_RUN_DIR}/${OUTPUT_NAME%.json}.log" 2>&1
