#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/Volumes/Betty/II42/m1960-historical-selftrain-replay-v1}"
DATASETS="${DATASETS:-nq dbpedia-entity hotpotqa fever climate-fever msmarco}"

mkdir -p "${RUN_ROOT}/logs"

for dataset in ${DATASETS}; do
    echo "[m1960-full15-native] dataset=${dataset}" >&2
    DATASET="${dataset}" \
        RUN_ROOT="${RUN_ROOT}" \
        bash scripts/run_m1960_native_replay_local.sh \
        > "${RUN_ROOT}/logs/${dataset}_native.log" 2>&1
done
