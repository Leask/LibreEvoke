#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-/home/huoju/leask/dev/ii42-m327-work}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1945-all-source-selector-v1}
DATASETS=${DATASETS:-fiqa,scifact}
MAXIMUM_QUERIES=${MAXIMUM_QUERIES:-64}
MINIMUM_DATASETS=${MINIMUM_DATASETS:-2}
MINIMUM_RESIDUAL_QUERIES=${MINIMUM_RESIDUAL_QUERIES:-2}
SEMANTIC_ROOT=${SEMANTIC_ROOT:-${REPO}/runs/m1916_p1_m1914_common_native_v1/m1914_surfaces}
LEXICAL_ROOT=${LEXICAL_ROOT:-${REPO}/runs/m1930_lexical_posting_cache_v1}
M1931_JSON=${M1931_JSON:-/home/huoju/leask/runs/ii42-m1931-query-local-calibration-v2/matrix.json}

mkdir -p "${RUN_ROOT}"

exec docker run --rm --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${REPO}" \
    "${IMAGE}" \
    python scripts/audit_m1945_all_source_selector_canary.py \
    --semantic-root "${SEMANTIC_ROOT}" \
    --lexical-root "${LEXICAL_ROOT}" \
    --m1931-json "${M1931_JSON}" \
    --datasets "${DATASETS}" \
    --maximum-queries "${MAXIMUM_QUERIES}" \
    --minimum-datasets "${MINIMUM_DATASETS}" \
    --minimum-residual-queries-per-dataset \
        "${MINIMUM_RESIDUAL_QUERIES}" \
    --output-json "${RUN_ROOT}/m1945_all_source_selector.json" \
    --output-md "${RUN_ROOT}/m1945_all_source_selector.md"
