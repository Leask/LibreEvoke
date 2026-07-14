#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-/home/huoju/leask/dev/ii42-m327-work}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1944-full-tail-separability-v1}
DATASETS=${DATASETS:-fiqa,scifact}
MAXIMUM_QUERIES=${MAXIMUM_QUERIES:-64}
SEMANTIC_ROOT=${SEMANTIC_ROOT:-${REPO}/runs/m1916_p1_m1914_common_native_v1/m1914_surfaces}
LEXICAL_ROOT=${LEXICAL_ROOT:-${REPO}/runs/m1930_lexical_posting_cache_v1}
M1931_JSON=${M1931_JSON:-/home/huoju/leask/runs/ii42-m1931-query-local-calibration-v2/matrix.json}

mkdir -p "${RUN_ROOT}"

exec docker run --rm --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${REPO}" \
    "${IMAGE}" \
    python scripts/audit_m1944_full_tail_latent_separability.py \
    --semantic-root "${SEMANTIC_ROOT}" \
    --lexical-root "${LEXICAL_ROOT}" \
    --m1931-json "${M1931_JSON}" \
    --datasets "${DATASETS}" \
    --maximum-queries "${MAXIMUM_QUERIES}" \
    --output-json "${RUN_ROOT}/m1944_full_tail_separability.json" \
    --output-md "${RUN_ROOT}/m1944_full_tail_separability.md"
