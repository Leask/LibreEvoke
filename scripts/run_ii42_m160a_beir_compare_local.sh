#!/usr/bin/env bash

set -euo pipefail

DATASETS=${DATASETS:-"scifact nfcorpus trec-covid"}
BASE_RUN_ROOT=${BASE_RUN_ROOT:-/home/huoju/leask/runs/ii42-m160a-beir-local-compare-c6-v1}
QUERY_SOURCE_ROOT=${QUERY_SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1}

run_one() {
    local label=$1
    local checkpoint=$2
    local run_root="$BASE_RUN_ROOT/$label"

    echo "==== $(date -Is) start $label ===="
    RUN_ROOT="$run_root" \
        CHECKPOINT="$checkpoint" \
        DATASETS="$DATASETS" \
        QUERY_SOURCE_ROOT="$QUERY_SOURCE_ROOT" \
        ALLOW_REMOTE_QUERY_COPY=0 \
        bash scripts/run_ii42_m160a_next_beir_local_smoke.sh
    echo "==== $(date -Is) done $label ===="
}

run_one \
    complex_c6 \
    /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-official-dense-miss-v1/bm25sae_stageb_best.pt

run_one \
    simple_c6 \
    /home/huoju/leask/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt

echo "==== $(date -Is) existing b2 baseline ===="
echo "/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1"
