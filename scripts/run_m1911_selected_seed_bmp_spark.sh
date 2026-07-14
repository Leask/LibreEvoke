#!/usr/bin/env bash
set -euo pipefail

M1900_BASE="${M1900_BASE:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
M1910_BASE="${M1910_BASE:-/home/huoju/leask/runs/ii42-m1910-latent-terms-native-bmp-v1}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1911-nomic-selected-seed-bmp-v1}"
SOURCE_DIR="${SOURCE_DIR:-${M1900_BASE}/source}"
TRAINING_SUMMARY="${TRAINING_SUMMARY:-${M1900_BASE}/runs/m1911b-nomic-topk-sae-v1/summary.json}"
FIQA_SUMMARY="${FIQA_SUMMARY:-${M1900_BASE}/runs/m1911c-nomic-fiqa-summary-v1/summary.json}"
SURFACE_ROOT="${SURFACE_ROOT:-${M1900_BASE}/runs/m1911c-nomic-fiqa-surfaces-v1}"
RUNNER="${RUNNER:-${SOURCE_DIR}/scripts/run_m1910_latent_terms_bmp_benchmark_spark.sh}"
LOCK_DIR="${LOCK_DIR:-${M1900_BASE}/locks}"

required=(
    "${TRAINING_SUMMARY}"
    "${FIQA_SUMMARY}"
    "${RUNNER}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1911 selected-seed BMP input: %s\n' "${path}" >&2
        exit 66
    fi
done
if ! command -v jq >/dev/null; then
    printf 'M1911 selected-seed BMP requires jq on the host\n' >&2
    exit 69
fi

training_schema=$(jq -er '.schema' "${TRAINING_SUMMARY}")
fiqa_schema=$(jq -er '.schema' "${FIQA_SUMMARY}")
if [[ "${training_schema}" != 'm1911_nomic_latent_terms_sae_v1' ]]; then
    printf 'invalid M1911 training summary schema: %s\n' "${training_schema}" >&2
    exit 65
fi
if [[ "${fiqa_schema}" != 'm1911_nomic_latent_terms_fiqa_summary_v1' ]]; then
    printf 'invalid M1911 FiQA summary schema: %s\n' "${fiqa_schema}" >&2
    exit 65
fi

selected_seed=$(jq -er '.selected_seed | tonumber' "${TRAINING_SUMMARY}")
fiqa_seed=$(jq -er '.selected_seed | tonumber' "${FIQA_SUMMARY}")
selected_checkpoint=$(jq -er '.selected_checkpoint' "${TRAINING_SUMMARY}")
seed_surface="${SURFACE_ROOT}/seed-${selected_seed}"
surface_checkpoint=$(jq -er '.config.checkpoint' "${seed_surface}/summary.json")
if [[ "${selected_seed}" != "${fiqa_seed}" ]]; then
    printf 'M1911 selected seed changed after retrieval: train=%s fiqa=%s\n' \
        "${selected_seed}" "${fiqa_seed}" >&2
    exit 65
fi
if [[ "$(readlink -f "${selected_checkpoint}")" != \
    "$(readlink -f "${surface_checkpoint}")" ]]; then
    printf 'M1911 selected surface uses the wrong checkpoint\n' >&2
    exit 65
fi

mkdir -p "${LOCK_DIR}" "${RUN_ROOT}"
exec 9>"${LOCK_DIR}/m1911-selected-seed-bmp.lock"
if ! flock -n 9; then
    printf 'another M1911 selected-seed BMP runner owns the lock\n' >&2
    exit 75
fi

full_summary="${RUN_ROOT}/runs/m1910-full-fiqa-b16-u32-v1/summary.json"
prune_summary="${RUN_ROOT}/runs/m1910-prune1-fiqa-b16-u32-v1/summary.json"
if [[ -s "${full_summary}" && -s "${prune_summary}" ]]; then
    printf 'M1911 selected-seed BMP already complete: seed=%s\n' \
        "${selected_seed}"
    exit 0
fi

BASE="${M1910_BASE}" \
SURFACE_ROOT="${seed_surface}" \
INDEX_DIR="${RUN_ROOT}/indexes" \
RUN_DIR="${RUN_ROOT}/runs" \
LOG_DIR="${RUN_ROOT}/logs" \
bash "${RUNNER}"

test -s "${full_summary}"
test -s "${prune_summary}"
