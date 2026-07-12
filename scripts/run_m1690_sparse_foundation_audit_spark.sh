#!/usr/bin/env bash
set -euo pipefail

SOURCE_ROOT=${SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1/source}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1}
DATA_DIR=${DATA_DIR:-${RUN_ROOT}/data/opensearch-msmarco-hard-negatives}
OPENSEARCH_REPO=${OPENSEARCH_REPO:-${RUN_ROOT}/references/opensearch-sparse-model-tuning-sample}
SPLADE_REPO=${SPLADE_REPO:-${RUN_ROOT}/references/splade}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/m1690-s0-readiness-v1}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}

mkdir -p "${OUTPUT_DIR}"

docker run --rm \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_ROOT}" \
    "${IMAGE}" \
    python scripts/audit_m1690_sparse_foundation_readiness.py \
        --data-dir "${DATA_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --opensearch-repo "${OPENSEARCH_REPO}" \
        --splade-repo "${SPLADE_REPO}"
