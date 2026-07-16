#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
SOURCE_ROOT="${SOURCE_ROOT:-${RUN_ROOT}/source}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
DATASETS="${DATASETS:-nfcorpus scifact arguana fiqa scidocs trec-covid webis-touche2020 quora cqadupstack}"

test -f "${SOURCE_ROOT}/scripts/materialize_m1961_m190_df_pruned_queries.py"

for dataset in ${DATASETS}; do
    echo "[m1961-materialize] dataset=${dataset}" >&2
    docker run --rm \
        --ipc=host \
        -v "${RUN_ROOT}:/run" \
        -v "${SOURCE_ROOT}:/workspace:ro" \
        -w /workspace \
        "${IMAGE}" \
        python3 scripts/materialize_m1961_m190_df_pruned_queries.py \
            --run-root /run \
            --dataset "${dataset}"
done
