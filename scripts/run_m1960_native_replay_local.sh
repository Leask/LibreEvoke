#!/usr/bin/env bash
set -euo pipefail

DATASET="${DATASET:-nfcorpus}"
SAFE_DATASET="${DATASET//-/_}"
BASE_SCHEMA="${BASE_SCHEMA:-ii42_beir15}"
M1960_SCHEMA="${M1960_SCHEMA:-ii42_m1960}"
TABLESPACE="${TABLESPACE:-ii42_m603_betty}"
DSN="${DSN:-dbname=postgres}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUN_ROOT="${RUN_ROOT:-/Volumes/Betty/II42/m1960-historical-selftrain-replay-v1}"
SURFACE_DIR="${RUN_ROOT}/surfaces/${DATASET}"
NATIVE_DIR="${RUN_ROOT}/native"
RESULT_DIR="${RUN_ROOT}/results/${DATASET}"
DENSE_RANKINGS="${DENSE_RANKINGS:-runs/m603_p1_native_dense_rankings_v1/${DATASET}/dense_rankings.jsonl}"

RAW_ATOMS="${M1960_SCHEMA}.raw_atoms_${SAFE_DATASET}"
RAW_POSTINGS="${M1960_SCHEMA}.raw_postings_${SAFE_DATASET}"
LATENT_ATOMS="${M1960_SCHEMA}.latent_atoms_${SAFE_DATASET}"
LATENT_POSTINGS="${M1960_SCHEMA}.latent_postings_${SAFE_DATASET}"
DOCS_TABLE="${BASE_SCHEMA}.docs_${SAFE_DATASET}"
BM25_INDEX="${BASE_SCHEMA}.docs_${SAFE_DATASET}_bm25_idx"

for path in \
    "${SURFACE_DIR}/${DATASET}.document_ids.txt" \
    "${SURFACE_DIR}/${DATASET}.query_ids.txt" \
    "${SURFACE_DIR}/${DATASET}.sae.documents.npz" \
    "${SURFACE_DIR}/${DATASET}.sae.queries.npz" \
    "${SURFACE_DIR}/${DATASET}.sae.queries.jsonl" \
    "${SURFACE_DIR}/${DATASET}.latent_bm25.documents.npz" \
    "${SURFACE_DIR}/${DATASET}.latent_bm25.queries.npz" \
    "${SURFACE_DIR}/${DATASET}.latent_bm25.queries.jsonl" \
    "${DENSE_RANKINGS}"
do
    if [[ ! -f "${path}" ]]; then
        echo "missing M1960 input: ${path}" >&2
        exit 1
    fi
done

mkdir -p "${NATIVE_DIR}" "${RESULT_DIR}"

"${PYTHON_BIN}" scripts/verify_m1960_surface_manifest.py \
    --surface-dir "${SURFACE_DIR}" \
    --dataset "${DATASET}" \
    > "${NATIVE_DIR}/${DATASET}.surface-verify.json"

publish_surface() {
    local route="$1"
    local documents="$2"
    local queries="$3"
    local atoms="$4"
    local postings="$5"
    local output_prefix="$6"

    "${PYTHON_BIN}" scripts/prepare_m1916_sparse_npz_pg.py \
        --documents "${documents}" \
        --queries "${queries}" \
        --document-ids "${SURFACE_DIR}/${DATASET}.document_ids.txt" \
        --query-ids "${SURFACE_DIR}/${DATASET}.query_ids.txt" \
        --dataset "${DATASET}" \
        --route "${route}" \
        --base-schema "${BASE_SCHEMA}" \
        --base-doc-table "${DOCS_TABLE}" \
        --atom-relation "${atoms}" \
        --postings-relation "${postings}" \
        --query-output \
        "${NATIVE_DIR}/${DATASET}.${output_prefix}.queries.jsonl" \
        --manifest-output \
        "${NATIVE_DIR}/${DATASET}.${output_prefix}.publish.json" \
        --tablespace "${TABLESPACE}" \
        --dsn "${DSN}" \
        --reuse
}

evaluate_surface() {
    local mode="$1"
    local atoms="$2"
    local postings="$3"
    local queries="$4"
    local output_name="$5"
    shift 5

    mkdir -p "${RESULT_DIR}/${output_name}"
    "${PYTHON_BIN}" scripts/evaluate_p1_native_atoms_pg.py \
        --dsn "${DSN}" \
        --dataset "${DATASET}" \
        --doc-atom-table "${atoms}" \
        --query-atoms-jsonl "${queries}" \
        --base-schema "${BASE_SCHEMA}" \
        --semantic-backend postings \
        --atom-postings-table "${postings}" \
        --query-mode "${mode}" \
        --dense-ranking-jsonl "${DENSE_RANKINGS}" \
        --k 1000 \
        --relevance-trace-output-jsonl \
        "${RESULT_DIR}/${output_name}/relevance-trace.jsonl" \
        --output-json "${RESULT_DIR}/${output_name}/summary.json" \
        --output-md "${RESULT_DIR}/${output_name}/summary.md" \
        "$@"
}

publish_surface \
    m1960_m190_raw_sae \
    "${SURFACE_DIR}/${DATASET}.sae.documents.npz" \
    "${SURFACE_DIR}/${DATASET}.sae.queries.npz" \
    "${RAW_ATOMS}" \
    "${RAW_POSTINGS}" \
    raw

publish_surface \
    m1960_m190_latent_binary_bm25 \
    "${SURFACE_DIR}/${DATASET}.latent_bm25.documents.npz" \
    "${SURFACE_DIR}/${DATASET}.latent_bm25.queries.npz" \
    "${LATENT_ATOMS}" \
    "${LATENT_POSTINGS}" \
    latent

evaluate_surface \
    atom \
    "${RAW_ATOMS}" \
    "${RAW_POSTINGS}" \
    "${SURFACE_DIR}/${DATASET}.sae.queries.jsonl" \
    raw

evaluate_surface \
    atom \
    "${LATENT_ATOMS}" \
    "${LATENT_POSTINGS}" \
    "${SURFACE_DIR}/${DATASET}.latent_bm25.queries.jsonl" \
    latent

evaluate_surface \
    hybrid \
    "${LATENT_ATOMS}" \
    "${LATENT_POSTINGS}" \
    "${SURFACE_DIR}/${DATASET}.latent_bm25.queries.jsonl" \
    latent_bm25_w050 \
    --bm25-index-regclass "${BM25_INDEX}" \
    --docs-table "${DOCS_TABLE}" \
    --semantic-weight 1.0 \
    --bm25-weight 0.5 \
    --semantic-candidate-k 1000 \
    --bm25-candidate-k 1000 \
    --fusion score \
    --semantic-normalizer minmax \
    --bm25-normalizer minmax
