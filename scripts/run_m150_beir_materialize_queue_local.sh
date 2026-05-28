#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-huoju@100.123.2.95}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
RUNS_ROOT=${RUNS_ROOT:-$REMOTE_ROOT/runs}
RUN_ROOT=${RUN_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}
SKIP_PREPARE_IF_EXISTS=${SKIP_PREPARE_IF_EXISTS:-0}

DATASETS=${DATASETS:-"trec-covid fiqa scidocs nq hotpotqa msmarco webis-touche2020 dbpedia-entity fever climate-fever cqadupstack quora nfcorpus scifact arguana"}

remote_exists() {
    ssh "$SPARK_HOST" "test -e '$1'"
}

wait_session() {
    local session=$1
    while ssh "$SPARK_HOST" "tmux has-session -t '$session' >/dev/null 2>&1"; do
        sleep 60
    done
}

run_dataset() {
    local dataset=$1
    local safe_dataset=${dataset//[^A-Za-z0-9_]/_}
    local marker="$RUN_ROOT/$dataset/.materialized_done"
    local session="bm25sae_m150_materialize_$safe_dataset"
    if remote_exists "$marker"; then
        echo "skip completed $dataset"
        return
    fi
    echo "start materialization $dataset"
    env \
        SPARK_HOST="$SPARK_HOST" \
        REMOTE_ROOT="$REMOTE_ROOT" \
        RUN_ROOT="$RUN_ROOT" \
        SKIP_PREPARE_IF_EXISTS="$SKIP_PREPARE_IF_EXISTS" \
        DATASET="$dataset" \
        SESSION="$session" \
        CONTAINER="$session" \
        bash scripts/run_m150_beir_materialize_dataset_spark.sh
    wait_session "$session"
    if ! remote_exists "$marker"; then
        echo "missing materialization marker: $marker" >&2
        return 1
    fi
}

for dataset in $DATASETS; do
    run_dataset "$dataset"
done
