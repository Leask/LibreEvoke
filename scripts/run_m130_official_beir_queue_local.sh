#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-huoju@100.123.2.95}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
RUNS_ROOT=${RUNS_ROOT:-$REMOTE_ROOT/runs}
DATA_ROOT=${DATA_ROOT:-$REMOTE_ROOT/data}
RUN_NAME=${RUN_NAME:-m130-official-beir}
EXCLUDE_QUERY_IDS_JSON=${EXCLUDE_QUERY_IDS_JSON:-$RUNS_ROOT/m130_train_raw_query_ids_by_dataset.json}
WAIT_FOR_FULL_SYNC=${WAIT_FOR_FULL_SYNC:-0}
REUSE_DOCS_BASE=${REUSE_DOCS_BASE:-}
DOC_ACTIVE_K=${DOC_ACTIVE_K:-64}
QUERY_ACTIVE_K=${QUERY_ACTIVE_K:-80}
MAX_DF_RATIO=${MAX_DF_RATIO:-1.0}

DATASETS=${DATASETS:-"nfcorpus scifact arguana scidocs fiqa trec-covid webis-touche2020 cqadupstack quora nq dbpedia-entity hotpotqa fever climate-fever msmarco"}

remote_exists() {
    ssh "$SPARK_HOST" "test -e '$1'"
}

wait_session() {
    local session=$1
    while ssh "$SPARK_HOST" "tmux has-session -t '$session' >/dev/null 2>&1"; do
        sleep 30
    done
}

wait_full_sync() {
    if [ "$WAIT_FOR_FULL_SYNC" != "1" ]; then
        return
    fi
    local marker="$DATA_ROOT/beir_official/.m130_full_sync_done"
    until remote_exists "$marker"; do
        echo "waiting for BEIR raw sync marker: $marker"
        sleep 60
    done
}

run_split() {
    local dataset=$1
    local split=$2
    local eval_json="$RUNS_ROOT/$RUN_NAME/$split/$dataset/eval/m110_full_corpus_index_eval.json"
    if remote_exists "$eval_json"; then
        echo "skip completed $split/$dataset"
        return
    fi

    local session_split=${split//[^A-Za-z0-9_]/_}
    local run_safe_name=${RUN_NAME//[^A-Za-z0-9_]/_}
    local session="${run_safe_name}_${session_split}_$dataset"
    local work_root="$RUNS_ROOT/$RUN_NAME/$split/$dataset"
    local log_path="$REMOTE_ROOT/logs/${run_safe_name}_${split}_$dataset.log"
    local reuse=()
    local exclude=()
    local qrel_doc_prefix=()
    if [ -n "$REUSE_DOCS_BASE" ]; then
        reuse=(
            REUSE_DOCS_FROM="$REUSE_DOCS_BASE/$dataset"
        )
        qrel_doc_prefix=(
            QREL_DOC_ID_PREFIX="beir15:$dataset:d:"
        )
    elif [ "$split" = "strict-heldout" ]; then
        reuse=(
            REUSE_DOCS_FROM="$RUNS_ROOT/$RUN_NAME/all-test/$dataset"
        )
        exclude=(EXCLUDE_QUERY_IDS_JSON="$EXCLUDE_QUERY_IDS_JSON")
    fi
    if [ "$split" = "strict-heldout" ]; then
        exclude=(EXCLUDE_QUERY_IDS_JSON="$EXCLUDE_QUERY_IDS_JSON")
    fi

    echo "start $split/$dataset"
    env \
        DATASET="$dataset" \
        SPLIT_NAME="$split" \
        SPARK_HOST="$SPARK_HOST" \
        REMOTE_ROOT="$REMOTE_ROOT" \
        RUNS_ROOT="$RUNS_ROOT" \
        DATA_ROOT="$DATA_ROOT" \
        RUN_NAME="$RUN_NAME" \
        WORK_ROOT="$work_root" \
        SESSION="$session" \
        CONTAINER="$session" \
        LOG="$log_path" \
        DOC_ACTIVE_K="$DOC_ACTIVE_K" \
        QUERY_ACTIVE_K="$QUERY_ACTIVE_K" \
        MAX_DF_RATIO="$MAX_DF_RATIO" \
        "${reuse[@]}" \
        "${exclude[@]}" \
        "${qrel_doc_prefix[@]}" \
        bash scripts/run_m130_official_beir_dataset_spark.sh
    wait_session "$session"
    if ! remote_exists "$eval_json"; then
        echo "missing eval after run: $eval_json" >&2
        return 1
    fi
}

main() {
    wait_full_sync
    for dataset in $DATASETS; do
        run_split "$dataset" all-test
        run_split "$dataset" strict-heldout
    done
}

main "$@"
