#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-runs/m1920_thresholded_checkpoint_native_v1}"
SOURCE_CACHE="${SOURCE_CACHE:-runs/m1918_opensearch_checkpoint_native_v1/cache}"
SOURCE_AUDIT="${SOURCE_AUDIT:-runs/m1918_opensearch_checkpoint_native_v1/audits}"
BASE_SURFACE_ROOT="${BASE_SURFACE_ROOT:-runs/m1917_tri_parent_common_native_v1/opensearch_surfaces}"
BASE_RESULT_ROOT="${BASE_RESULT_ROOT:-runs/m1917_tri_parent_common_native_v1/results}"
RAW_RESULT_ROOT="${RAW_RESULT_ROOT:-runs/m1918_opensearch_checkpoint_native_v1/results}"
DENSE_ROOT="${DENSE_ROOT:-runs/m603_p1_native_dense_rankings_v1}"
RESULT_ROOT="${RESULT_ROOT:-${ROOT}/results}"
DATASETS_CSV="${DATASETS:-fiqa,arguana,nfcorpus,scifact}"
BASE_SCHEMA="${BASE_SCHEMA:-ii42_beir15}"
TARGET_SCHEMA="${TARGET_SCHEMA:-ii42_m1920}"
TABLESPACE="${TABLESPACE:-ii42_m603_betty}"
DSN="${DSN:-dbname=postgres}"
THRESHOLD="${THRESHOLD:-0.05}"
PYTHON="${PYTHON:-python3}"
WARMUP_QUERIES="${WARMUP_QUERIES:-32}"
FORCE_EVAL="${FORCE_EVAL:-0}"

IFS=',' read -r -a datasets <<< "${DATASETS_CSV}"
mkdir -p "${ROOT}/cache" "${ROOT}/manifests" "${ROOT}/queries" "${RESULT_ROOT}"

for dataset in "${datasets[@]}"; do
    dataset="${dataset//[[:space:]]/}"
    [[ -n "${dataset}" ]] || continue
    slug="${dataset//-/_}"
    prefix="${BASE_SURFACE_ROOT}/${dataset}/${dataset}"
    audit="${SOURCE_AUDIT}/${dataset}.json"
    [[ -s "${audit}" ]] || {
        printf 'missing exact-source M1918 audit: %s\n' "${audit}" >&2
        exit 66
    }
    for kind in documents queries; do
        source="${SOURCE_CACHE}/${dataset}.${kind}.npz"
        output="${ROOT}/cache/${dataset}.${kind}.npz"
        manifest="${ROOT}/cache/${dataset}.${kind}.manifest.json"
        "${PYTHON}" scripts/prune_m1920_checkpoint_surface.py \
            --input "${source}" \
            --output "${output}" \
            --threshold "${THRESHOLD}" \
            --manifest-output "${manifest}"
    done

    atom_relation="${TARGET_SCHEMA}.${slug}_opensearch_m1920_t005_atoms"
    postings_relation="${TARGET_SCHEMA}.${slug}_opensearch_m1920_t005_postings"
    query_output="${ROOT}/queries/${dataset}.opensearch_m1920_t005.jsonl"
    "${PYTHON}" scripts/prepare_m1916_sparse_npz_pg.py \
        --documents "${ROOT}/cache/${dataset}.documents.npz" \
        --queries "${ROOT}/cache/${dataset}.queries.npz" \
        --document-ids "${prefix}.document_ids.txt" \
        --query-ids "${prefix}.query_ids.txt" \
        --dataset "${dataset}" \
        --route opensearch_m1920_t005 \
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

    output_dir="${RESULT_ROOT}/${dataset}/opensearch_m1920_t005"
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

"${PYTHON}" scripts/summarize_m1920_thresholded_native.py \
    --baseline-root "${BASE_RESULT_ROOT}" \
    --raw-root "${RAW_RESULT_ROOT}" \
    --candidate-root "${RESULT_ROOT}" \
    --datasets "${DATASETS_CSV}" \
    --threshold "${THRESHOLD}" \
    --output-json "${ROOT}/m1920-thresholded-checkpoint-native.json" \
    --output-md docs/research-reports/m1900-m1999/ii42-m1920-thresholded-checkpoint-native-report.md
