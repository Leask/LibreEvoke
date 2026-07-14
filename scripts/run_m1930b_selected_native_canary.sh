#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
DSN="${DSN:-dbname=postgres}"
BASE_SCHEMA="${BASE_SCHEMA:-ii42_beir15}"
TARGET_SCHEMA="${TARGET_SCHEMA:-ii42_m1930b}"
TABLESPACE="${TABLESPACE:-ii42_m603_betty}"
SURFACE_ROOT="${SURFACE_ROOT:-runs/m1930b_one_index_additive_closure_v1/selected}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/m1930b_selected_native_v1}"
DATASETS="${DATASETS:-nfcorpus scifact}"
ROUTE="${ROUTE:-m1930b_b1_qall_s0.5}"

mkdir -p "${OUTPUT_ROOT}/queries" "${OUTPUT_ROOT}/manifests"
mkdir -p "${OUTPUT_ROOT}/results"

for dataset in ${DATASETS}; do
    safe_dataset="${dataset//-/_}"
    surface_dir="${SURFACE_ROOT}/${dataset}"
    atom_relation="${TARGET_SCHEMA}.${safe_dataset}_atoms"
    postings_relation="${TARGET_SCHEMA}.${safe_dataset}_postings"
    query_jsonl="${OUTPUT_ROOT}/queries/${dataset}.jsonl"
    manifest="${OUTPUT_ROOT}/manifests/${dataset}.json"
    result_dir="${OUTPUT_ROOT}/results/${dataset}"

    required=(
        "${surface_dir}/${dataset}.documents.npz"
        "${surface_dir}/${dataset}.queries.npz"
        "${surface_dir}/${dataset}.document_ids.txt"
        "${surface_dir}/${dataset}.query_ids.txt"
    )
    for path in "${required[@]}"; do
        if [[ ! -s "${path}" ]]; then
            printf 'missing M1930B selected input: %s\n' "${path}" >&2
            exit 66
        fi
    done

    mkdir -p "${result_dir}"
    "${PYTHON_BIN}" scripts/prepare_m1916_sparse_npz_pg.py \
        --documents "${surface_dir}/${dataset}.documents.npz" \
        --queries "${surface_dir}/${dataset}.queries.npz" \
        --document-ids "${surface_dir}/${dataset}.document_ids.txt" \
        --query-ids "${surface_dir}/${dataset}.query_ids.txt" \
        --dataset "${dataset}" \
        --route "${ROUTE}" \
        --base-schema "${BASE_SCHEMA}" \
        --base-doc-table "${BASE_SCHEMA}.docs_${safe_dataset}" \
        --atom-relation "${atom_relation}" \
        --postings-relation "${postings_relation}" \
        --query-output "${query_jsonl}" \
        --manifest-output "${manifest}" \
        --document-id-prefix "beir15:${dataset}:d:" \
        --query-id-prefix "beir15:${dataset}:q:" \
        --tablespace "${TABLESPACE}" \
        --dsn "${DSN}" \
        --reuse

    "${PYTHON_BIN}" scripts/evaluate_p1_native_atoms_pg.py \
        --dsn "${DSN}" \
        --dataset "${dataset}" \
        --doc-atom-table "${atom_relation}" \
        --query-atoms-jsonl "${query_jsonl}" \
        --base-schema "${BASE_SCHEMA}" \
        --semantic-backend postings \
        --atom-postings-table "${postings_relation}" \
        --query-mode atom \
        --k 1000 \
        --relevance-trace-output-jsonl \
        "${result_dir}/relevance-trace.jsonl" \
        --output-json "${result_dir}/summary.json" \
        --output-md "${result_dir}/summary.md"
done
