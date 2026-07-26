#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-runs/m1917_tri_parent_common_native_v1}"
M1916_ROOT="${M1916_ROOT:-runs/m1916_p1_m1914_common_native_v1}"
OPENSEARCH_ROOT="${OPENSEARCH_ROOT:-${ROOT}/opensearch_surfaces}"
P1_ROOT="${P1_ROOT:-runs/m603_p1_product_atoms_official_beir8_v1}"
DENSE_ROOT="${DENSE_ROOT:-runs/m603_p1_native_dense_rankings_v1}"
RESULT_ROOT="${RESULT_ROOT:-${ROOT}/results}"
DATASETS_CSV="${DATASETS:-fiqa,arguana,nfcorpus,scifact}"
BASE_SCHEMA="${BASE_SCHEMA:-ii42_beir15}"
P1_SCHEMA="${P1_SCHEMA:-ii42_p1}"
M1916_SCHEMA="${M1916_SCHEMA:-ii42_m1916}"
M1917_SCHEMA="${M1917_SCHEMA:-ii42_m1917}"
TABLESPACE="${TABLESPACE:-ii42_m603_betty}"
DSN="${DSN:-dbname=postgres}"
PYTHON="${PYTHON:-python3}"
WARMUP_QUERIES="${WARMUP_QUERIES:-32}"
FORCE="${FORCE:-0}"

IFS=',' read -r -a datasets <<< "${DATASETS_CSV}"
mkdir -p "${ROOT}/manifests" "${ROOT}/queries" "${RESULT_ROOT}"

run_evaluation() {
    local dataset="$1"
    local route="$2"
    local atom_relation="$3"
    local query_file="$4"
    local postings_relation="$5"
    local output_dir="${RESULT_ROOT}/${dataset}/${route}"
    local dense_file="${DENSE_ROOT}/${dataset}/dense_rankings.jsonl"
    local trace_file="${output_dir}/relevance-trace.jsonl"
    local common_args=(
        --dsn "${DSN}"
        --dataset "${dataset}"
        --doc-atom-table "${atom_relation}"
        --query-atoms-jsonl "${query_file}"
        --base-schema "${BASE_SCHEMA}"
        --semantic-backend postings
        --atom-postings-table "${postings_relation}"
        --dense-ranking-jsonl "${dense_file}"
        --k 1000
    )

    mkdir -p "${output_dir}"
    if [[ "${WARMUP_QUERIES}" -gt 0 ]] && \
        [[ ! -s "${output_dir}/warmup-summary.json" || "${FORCE}" == 1 ]]; then
        "${PYTHON}" scripts/evaluate_p1_native_atoms_pg.py \
            "${common_args[@]}" \
            --limit-queries "${WARMUP_QUERIES}" \
            --output-json "${output_dir}/warmup-summary.json" \
            --output-md "${output_dir}/warmup-summary.md"
    fi
    if [[ -s "${output_dir}/summary.json" ]] && \
        [[ -s "${trace_file}" ]] && [[ "${FORCE}" != 1 ]]; then
        printf 'reuse M1917 result: %s/%s\n' "${dataset}" "${route}"
        return
    fi
    "${PYTHON}" scripts/evaluate_p1_native_atoms_pg.py \
        "${common_args[@]}" \
        --relevance-trace-output-jsonl "${trace_file}" \
        --output-json "${output_dir}/summary.json" \
        --output-md "${output_dir}/summary.md"
}

for dataset in "${datasets[@]}"; do
    dataset="${dataset//[[:space:]]/}"
    [[ -n "${dataset}" ]] || continue
    slug="${dataset//-/_}"
    surface="${OPENSEARCH_ROOT}/${dataset}"
    p1_query="${P1_ROOT}/${dataset}/queries.p1_atoms.jsonl"
    m1914_query="${M1916_ROOT}/queries/${dataset}.m1914.jsonl"
    required=(
        "${surface}/${dataset}.documents.npz"
        "${surface}/${dataset}.queries.npz"
        "${surface}/${dataset}.document_ids.txt"
        "${surface}/${dataset}.query_ids.txt"
        "${p1_query}"
        "${m1914_query}"
        "${DENSE_ROOT}/${dataset}/dense_rankings.jsonl"
    )
    for path in "${required[@]}"; do
        if [[ ! -s "${path}" ]]; then
            printf 'missing M1917 input: %s\n' "${path}" >&2
            exit 66
        fi
    done

    opensearch_atom="${M1917_SCHEMA}.${slug}_opensearch_atoms"
    opensearch_postings="${M1917_SCHEMA}.${slug}_opensearch_postings"
    opensearch_query="${ROOT}/queries/${dataset}.opensearch.jsonl"
    "${PYTHON}" scripts/prepare_m1916_sparse_npz_pg.py \
        --documents "${surface}/${dataset}.documents.npz" \
        --queries "${surface}/${dataset}.queries.npz" \
        --document-ids "${surface}/${dataset}.document_ids.txt" \
        --query-ids "${surface}/${dataset}.query_ids.txt" \
        --dataset "${dataset}" \
        --route opensearch_sparse_v2 \
        --base-schema "${BASE_SCHEMA}" \
        --base-doc-table "${BASE_SCHEMA}.docs_${slug}" \
        --atom-relation "${opensearch_atom}" \
        --postings-relation "${opensearch_postings}" \
        --query-output "${opensearch_query}" \
        --manifest-output "${ROOT}/manifests/${dataset}.opensearch.json" \
        --document-id-prefix "beir15:${dataset}:d:" \
        --query-id-prefix "beir15:${dataset}:q:" \
        --tablespace "${TABLESPACE}" \
        --dsn "${DSN}" \
        --reuse

    run_evaluation \
        "${dataset}" p1 \
        "${P1_SCHEMA}.${slug}_p1_a010_atoms" \
        "${p1_query}" \
        "${M1916_SCHEMA}.${slug}_p1_postings"
    run_evaluation \
        "${dataset}" m1914 \
        "${M1916_SCHEMA}.${slug}_m1914_atoms" \
        "${m1914_query}" \
        "${M1916_SCHEMA}.${slug}_m1914_postings"
    run_evaluation \
        "${dataset}" opensearch \
        "${opensearch_atom}" \
        "${opensearch_query}" \
        "${opensearch_postings}"
done

"${PYTHON}" scripts/summarize_m1917_tri_parent_native.py \
    --input-root "${RESULT_ROOT}" \
    --datasets "${DATASETS_CSV}" \
    --output-json "${ROOT}/m1917-tri-parent-native-matrix.json" \
    --output-md docs/research-reports/m1900-m1999/ii42-m1917-tri-parent-native-report.md

"${PYTHON}" scripts/audit_m1917_parent_complementarity.py \
    --input-root "${RESULT_ROOT}" \
    --dense-root "${DENSE_ROOT}" \
    --datasets "${DATASETS_CSV}" \
    --output-json "${ROOT}/m1917-parent-complementarity.json" \
    --output-md docs/research-reports/m1900-m1999/ii42-m1917-parent-complementarity-report.md
