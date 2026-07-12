#!/usr/bin/env bash
set -euo pipefail

SOURCE_ROOT=${SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1/source}
RUN_ROOT=${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1690-sparse-foundation-v1}
SOURCE_DATA_DIR=${SOURCE_DATA_DIR:-${RUN_ROOT}/data/opensearch-msmarco-hard-negatives}
QUERY_PARQUET=${QUERY_PARQUET:-${RUN_ROOT}/data/beir-msmarco/queries/queries-00000-of-00001.parquet}
CORPUS_PARQUET=${CORPUS_PARQUET:-${RUN_ROOT}/data/beir-msmarco/corpus/corpus-00000-of-00001.parquet}
SPLIT_MANIFEST=${SPLIT_MANIFEST:-${RUN_ROOT}/runs/m1690-s0-readiness-v1/split_manifest.json}
OUTPUT_DIR=${OUTPUT_DIR:-${RUN_ROOT}/runs/m1690-s0-smoke-materialized-v1}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}

mkdir -p "${OUTPUT_DIR}"

docker run --rm \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_ROOT}" \
    "${IMAGE}" \
    python scripts/materialize_m1690_msmarco_text.py \
        --source-data-dir "${SOURCE_DATA_DIR}" \
        --query-parquet "${QUERY_PARQUET}" \
        --corpus-parquet "${CORPUS_PARQUET}" \
        --split-manifest "${SPLIT_MANIFEST}" \
        --output-dir "${OUTPUT_DIR}" \
        --surface smoke
