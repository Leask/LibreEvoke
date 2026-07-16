#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-/Volumes/Betty/II42/m1960-historical-selftrain-replay-v1}"
DATASETS="${DATASETS:-nfcorpus scifact arguana fiqa scidocs trec-covid webis-touche2020 quora cqadupstack}"
BASE_SCHEMA="${BASE_SCHEMA:-ii42_beir15}"
M1960_SCHEMA="${M1960_SCHEMA:-ii42_m1960}"
DSN="${DSN:-dbname=postgres}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

for dataset in ${DATASETS}; do
    safe_dataset="${dataset//-/_}"
    baseline="${RUN_ROOT}/results/${dataset}/raw/summary.json"
    derived="${RUN_ROOT}/derived/m1961/${dataset}.sae_df012.queries.jsonl"
    result_dir="${RUN_ROOT}/results/${dataset}/raw_df012"
    dense_rankings="runs/m603_p1_native_dense_rankings_v1/${dataset}/dense_rankings.jsonl"

    if [[ ! -f "${baseline}" ]]; then
        echo "missing frozen M1960 baseline: ${baseline}" >&2
        exit 1
    fi
    if [[ -f "${result_dir}/summary.json" ]]; then
        echo "[m1961-native] skip ready dataset=${dataset}" >&2
        continue
    fi

    "${PYTHON_BIN}" scripts/materialize_m1961_m190_df_pruned_queries.py \
        --run-root "${RUN_ROOT}" \
        --dataset "${dataset}" \
        --verify-only \
        > /dev/null

    mkdir -p "${result_dir}"
    echo "[m1961-native] dataset=${dataset}" >&2
    "${PYTHON_BIN}" scripts/evaluate_p1_native_atoms_pg.py \
        --dsn "${DSN}" \
        --dataset "${dataset}" \
        --doc-atom-table \
        "${M1960_SCHEMA}.raw_atoms_${safe_dataset}" \
        --query-atoms-jsonl "${derived}" \
        --base-schema "${BASE_SCHEMA}" \
        --semantic-backend postings \
        --atom-postings-table \
        "${M1960_SCHEMA}.raw_postings_${safe_dataset}" \
        --query-mode atom \
        --dense-ranking-jsonl "${dense_rankings}" \
        --k 1000 \
        --relevance-trace-output-jsonl \
        "${result_dir}/relevance-trace.jsonl" \
        --output-json "${result_dir}/summary.json" \
        --output-md "${result_dir}/summary.md"
done
