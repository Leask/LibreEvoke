#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-/home/huoju/leask/dev/ii42-m327-work}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1951-opensearch-query-calibration-v1}
SEMANTIC_ROOT=${SEMANTIC_ROOT:-${REPO}/runs/m1917_tri_parent_common_native_v1/opensearch_surfaces}
LEXICAL_ROOT=${LEXICAL_ROOT:-${REPO}/runs/m1930_lexical_posting_cache_v1}
RESULTS_ROOT=${RESULTS_ROOT:-${REPO}/runs/m1917_tri_parent_common_native_v1/results}
BM25_ROOT=${BM25_ROOT:-${REPO}/runs/m1520_native_bm25_rankings_v1}
REFERENCE_ID_ROOT=${REFERENCE_ID_ROOT:-${REPO}/runs/m1916_p1_m1914_common_native_v1/m1914_surfaces}
DATASETS=${DATASETS:-fiqa,arguana,nfcorpus,scifact}

mkdir -p "${RUN_ROOT}"

exec docker run --rm --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${REPO}" \
    "${IMAGE}" \
    python scripts/audit_m1931_query_local_source_calibration.py \
    --semantic-root "${SEMANTIC_ROOT}" \
    --lexical-root "${LEXICAL_ROOT}" \
    --semantic-results-root "${RESULTS_ROOT}" \
    --bm25-rankings-root "${BM25_ROOT}" \
    --reference-id-root "${REFERENCE_ID_ROOT}" \
    --semantic-results-route opensearch \
    --semantic-route-label opensearch \
    --report-title 'II-42 M1951 OpenSearch Fixed Query Calibration Transfer' \
    --output-schema m1951_opensearch_fixed_query_calibration_v1 \
    --require-semantic-manifest \
    --expected-model-id \
        opensearch-project/opensearch-neural-sparse-encoding-v2-distill \
    --expected-model-revision \
        269e6638b2c4f648996691f6d751495285d8f330 \
    --datasets "${DATASETS}" \
    --budget-ratio 1.0 \
    --modes rms \
    --multipliers 4 \
    --clip-min 0.25 \
    --clip-max 4.0 \
    --output-json "${RUN_ROOT}/m1951_opensearch_query_calibration.json" \
    --output-md "${RUN_ROOT}/m1951_opensearch_query_calibration.md"
