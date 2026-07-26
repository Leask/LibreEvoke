#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-runs/m1918_opensearch_checkpoint_native_v1}"
CACHE_ROOT="${CACHE_ROOT:-${ROOT}/cache}"
SOURCE_ROOT="${SOURCE_ROOT:-${ROOT}/source-exact}"
CHECKPOINT="${CHECKPOINT:-${ROOT}/checkpoint-selected.pt}"
BASE_SURFACE_ROOT="${BASE_SURFACE_ROOT:-runs/m1917_tri_parent_common_native_v1/opensearch_surfaces}"
BASE_RESULT_ROOT="${BASE_RESULT_ROOT:-runs/m1917_tri_parent_common_native_v1/results}"
DENSE_ROOT="${DENSE_ROOT:-runs/m603_p1_native_dense_rankings_v1}"
RESULT_ROOT="${RESULT_ROOT:-${ROOT}/results}"
DATASETS_CSV="${DATASETS:-fiqa,arguana,nfcorpus,scifact}"
BASE_SCHEMA="${BASE_SCHEMA:-ii42_beir15}"
TARGET_SCHEMA="${TARGET_SCHEMA:-ii42_m1918}"
TABLESPACE="${TABLESPACE:-ii42_m603_betty}"
DSN="${DSN:-dbname=postgres}"
PYTHON="${PYTHON:-python3}"
WARMUP_QUERIES="${WARMUP_QUERIES:-32}"
FORCE_EVAL="${FORCE_EVAL:-0}"

IFS=',' read -r -a datasets <<< "${DATASETS_CSV}"
mkdir -p "${ROOT}/audits" "${ROOT}/manifests" "${ROOT}/queries" "${RESULT_ROOT}"

for dataset in "${datasets[@]}"; do
    dataset="${dataset//[[:space:]]/}"
    [[ -n "${dataset}" ]] || continue
    slug="${dataset//-/_}"
    prefix="${BASE_SURFACE_ROOT}/${dataset}/${dataset}"
    documents="${CACHE_ROOT}/${dataset}.documents.npz"
    queries="${CACHE_ROOT}/${dataset}.queries.npz"
    documents_manifest="${CACHE_ROOT}/${dataset}.documents.manifest.json"
    queries_manifest="${CACHE_ROOT}/${dataset}.queries.manifest.json"
    candidate_documents_source="${SOURCE_ROOT}/${dataset}/documents.jsonl"
    candidate_queries_source="${SOURCE_ROOT}/${dataset}/queries.jsonl"
    required=(
        "${documents}"
        "${queries}"
        "${documents_manifest}"
        "${queries_manifest}"
        "${candidate_documents_source}"
        "${candidate_queries_source}"
        "${prefix}.document_ids.txt"
        "${prefix}.query_ids.txt"
        "${CHECKPOINT}"
        "${DENSE_ROOT}/${dataset}/dense_rankings.jsonl"
    )
    for path in "${required[@]}"; do
        if [[ ! -s "${path}" ]]; then
            printf 'missing M1918 native input: %s\n' "${path}" >&2
            exit 66
        fi
    done

    "${PYTHON}" scripts/audit_m1918_checkpoint_surface.py \
        --dataset "${dataset}" \
        --documents "${documents}" \
        --queries "${queries}" \
        --documents-manifest "${documents_manifest}" \
        --queries-manifest "${queries_manifest}" \
        --candidate-documents-source "${candidate_documents_source}" \
        --candidate-queries-source "${candidate_queries_source}" \
        --baseline-surface "${BASE_SURFACE_ROOT}/${dataset}" \
        --checkpoint "${CHECKPOINT}" \
        --output "${ROOT}/audits/${dataset}.json"

    atom_relation="${TARGET_SCHEMA}.${slug}_opensearch_step1024_atoms"
    postings_relation="${TARGET_SCHEMA}.${slug}_opensearch_step1024_postings"
    query_output="${ROOT}/queries/${dataset}.opensearch_m1918.jsonl"
    "${PYTHON}" scripts/prepare_m1916_sparse_npz_pg.py \
        --documents "${documents}" \
        --queries "${queries}" \
        --document-ids "${prefix}.document_ids.txt" \
        --query-ids "${prefix}.query_ids.txt" \
        --dataset "${dataset}" \
        --route opensearch_m1918_step1024 \
        --base-schema "${BASE_SCHEMA}" \
        --base-doc-table "${BASE_SCHEMA}.docs_${slug}" \
        --atom-relation "${atom_relation}" \
        --postings-relation "${postings_relation}" \
        --query-output "${query_output}" \
        --manifest-output "${ROOT}/manifests/${dataset}.json" \
        --document-id-prefix "beir15:${dataset}:d:" \
        --query-id-prefix "beir15:${dataset}:q:" \
        --tablespace "${TABLESPACE}" \
        --dsn "${DSN}" \
        --reuse

    output_dir="${RESULT_ROOT}/${dataset}/opensearch_m1918"
    mkdir -p "${output_dir}"
    common_args=(
        --dsn "${DSN}"
        --dataset "${dataset}"
        --doc-atom-table "${atom_relation}"
        --query-atoms-jsonl "${query_output}"
        --base-schema "${BASE_SCHEMA}"
        --semantic-backend postings
        --atom-postings-table "${postings_relation}"
        --dense-ranking-jsonl "${DENSE_ROOT}/${dataset}/dense_rankings.jsonl"
        --k 1000
    )
    if [[ "${WARMUP_QUERIES}" -gt 0 ]] && \
        [[ ! -s "${output_dir}/warmup-summary.json" || \
            "${FORCE_EVAL}" == 1 ]]; then
        "${PYTHON}" scripts/evaluate_p1_native_atoms_pg.py \
            "${common_args[@]}" \
            --limit-queries "${WARMUP_QUERIES}" \
            --output-json "${output_dir}/warmup-summary.json" \
            --output-md "${output_dir}/warmup-summary.md"
    fi
    if [[ ! -s "${output_dir}/summary.json" || "${FORCE_EVAL}" == 1 ]]; then
        "${PYTHON}" scripts/evaluate_p1_native_atoms_pg.py \
            "${common_args[@]}" \
            --relevance-trace-output-jsonl "${output_dir}/relevance-trace.jsonl" \
            --output-json "${output_dir}/summary.json" \
            --output-md "${output_dir}/summary.md"
    fi
done

"${PYTHON}" scripts/summarize_m1918_opensearch_checkpoint_native.py \
    --baseline-root "${BASE_RESULT_ROOT}" \
    --candidate-root "${RESULT_ROOT}" \
    --datasets "${DATASETS_CSV}" \
    --output-json "${ROOT}/m1918-opensearch-checkpoint-native.json" \
    --output-md docs/research-reports/m1900-m1999/ii42-m1918-opensearch-checkpoint-native-report.md
