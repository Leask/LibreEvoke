#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-/home/huoju/leask/dev/ii42-m327-work}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
SURFACE=${SURFACE:-selection}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1943-latent-observability-v1}
DATASETS=${DATASETS:-fiqa,scifact}
MAXIMUM_QUERIES=${MAXIMUM_QUERIES:-0}

if [[ ${SURFACE} == selection ]]; then
    SEMANTIC_ROOT=${SEMANTIC_ROOT:-${REPO}/runs/m1916_p1_m1914_common_native_v1/m1914_surfaces}
    LEXICAL_ROOT=${LEXICAL_ROOT:-${REPO}/runs/m1930_lexical_posting_cache_v1}
    M1931_JSON=${M1931_JSON:-/home/huoju/leask/runs/ii42-m1931-query-local-calibration-v2/matrix.json}
elif [[ ${SURFACE} == unseen ]]; then
    SEMANTIC_ROOT=${SEMANTIC_ROOT:-/home/huoju/leask/runs/ii42-m1934-fixed-budget-unseen-v1/surfaces}
    LEXICAL_ROOT=${LEXICAL_ROOT:-/home/huoju/leask/runs/ii42-m1934-fixed-budget-unseen-v1/lexical}
    M1931_JSON=${M1931_JSON:-${REPO}/runs/m1931_query_local_calibration_v2/matrix.json}
else
    echo "unknown SURFACE=${SURFACE}" >&2
    exit 2
fi

OUTPUT_ROOT=${RUN_ROOT}/${SURFACE}
mkdir -p "${OUTPUT_ROOT}"

exec docker run --rm --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${REPO}" \
    "${IMAGE}" \
    python scripts/audit_m1943_cross_corpus_latent_observability.py \
    --semantic-root "${SEMANTIC_ROOT}" \
    --lexical-root "${LEXICAL_ROOT}" \
    --m1931-json "${M1931_JSON}" \
    --datasets "${DATASETS}" \
    --maximum-queries "${MAXIMUM_QUERIES}" \
    --output-json "${OUTPUT_ROOT}/m1943_latent_observability.json" \
    --output-md "${OUTPUT_ROOT}/m1943_latent_observability.md"
