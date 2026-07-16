#!/usr/bin/env bash
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-spark-1}"
REMOTE_RUN_ROOT="${REMOTE_RUN_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
LOCAL_RUN_ROOT="${LOCAL_RUN_ROOT:-/Volumes/Betty/II42/m1960-historical-selftrain-replay-v1}"
DATASETS="${DATASETS:-nq dbpedia-entity hotpotqa fever climate-fever}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RSYNC_RSH="ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=none"
RSYNC_RSH+=" -o ServerAliveInterval=60 -o ServerAliveCountMax=5"

mkdir -p "${LOCAL_RUN_ROOT}/surfaces"

for dataset in ${DATASETS}; do
    remote_surface="${REMOTE_RUN_ROOT}/surfaces/${dataset}"
    local_surface="${LOCAL_RUN_ROOT}/surfaces/${dataset}"
    echo "[m1960-sync] host=${REMOTE_HOST} dataset=${dataset}" >&2
    ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=none \
        -o ServerAliveInterval=60 -o ServerAliveCountMax=5 \
        "${REMOTE_HOST}" \
        "test -s '${remote_surface}/manifest.json'"
    mkdir -p "${local_surface}"
    rsync -a --partial \
        -e "${RSYNC_RSH}" \
        "${REMOTE_HOST}:${remote_surface}/" \
        "${local_surface}/"
    "${PYTHON_BIN}" scripts/verify_m1960_surface_manifest.py \
        --surface-dir "${local_surface}" \
        --dataset "${dataset}"
done
