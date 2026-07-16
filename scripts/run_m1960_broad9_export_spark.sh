#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
DATASETS="${DATASETS:-scidocs trec-covid webis-touche2020 quora cqadupstack}"

for dataset in ${DATASETS}; do
    manifest="${RUN_ROOT}/surfaces/${dataset}/manifest.json"
    reuse=0
    if [[ -f "${manifest}" ]]; then
        reuse=1
    fi
    echo "[m1960-broad9] dataset=${dataset} reuse=${reuse}" >&2
    DATASET="${dataset}" \
        REUSE="${reuse}" \
        RUN_ROOT="${RUN_ROOT}" \
        bash scripts/run_m1960_m190_checkpoint_export_spark.sh \
        > "${RUN_ROOT}/logs/${dataset}_export.log" 2>&1
done
