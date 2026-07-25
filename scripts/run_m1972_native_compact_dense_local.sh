#!/usr/bin/env bash
set -euo pipefail

DATASET="${DATASET:-fiqa}"
SAFE_DATASET="${DATASET//-/_}"
RUN_ROOT="${RUN_ROOT:-/Volumes/Betty/II42/m1972-native-compact-dense-v1}"
M1960_ROOT="${M1960_ROOT:-/Volumes/Betty/II42/m1960-historical-selftrain-replay-v1}"
DSN="${DSN:-dbname=postgres}"
BASE_SCHEMA="${BASE_SCHEMA:-ii42_beir15}"
PAYLOAD_SCHEMA="${PAYLOAD_SCHEMA:-ii42_m1972}"
TABLESPACE="${TABLESPACE:-ii42_m603_betty}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${RUN_ROOT}/artifacts/${DATASET}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/results/${DATASET}}"
QUERY_ATOMS="${QUERY_ATOMS:-${M1960_ROOT}/native/${DATASET}.latent.queries.jsonl}"
POSTINGS="${POSTINGS:-ii42_m1960.latent_postings_${SAFE_DATASET}}"
DOCS="${DOCS:-${BASE_SCHEMA}.docs_${SAFE_DATASET}}"
BM25_INDEX="${BM25_INDEX:-${BASE_SCHEMA}.docs_${SAFE_DATASET}_bm25_idx}"
PAYLOAD="${PAYLOAD:-${PAYLOAD_SCHEMA}.compact_dense_${SAFE_DATASET}}"
CORRECTION_DEPTH="${CORRECTION_DEPTH:-0}"
LIMIT_QUERIES="${LIMIT_QUERIES:-0}"

for path in "${ARTIFACT_DIR}/manifest.json" "${QUERY_ATOMS}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1972 native input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}/summary.json" ]]; then
    printf 'refusing to overwrite M1972 result: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi
mkdir -p "${RUN_ROOT}/native" "${OUTPUT_DIR}"

python3 scripts/publish_m1972_compact_dense_pg.py \
    --artifact-dir "${ARTIFACT_DIR}" \
    --dataset "${DATASET}" \
    --dsn "${DSN}" \
    --base-schema "${BASE_SCHEMA}" \
    --schema "${PAYLOAD_SCHEMA}" \
    --tablespace "${TABLESPACE}" \
    --reuse \
    --output-json "${RUN_ROOT}/native/${DATASET}.publish.json"

python3 scripts/evaluate_m1972_native_compact_dense_pg.py \
    --dsn "${DSN}" \
    --dataset "${DATASET}" \
    --base-schema "${BASE_SCHEMA}" \
    --query-atoms-jsonl "${QUERY_ATOMS}" \
    --postings-relation "${POSTINGS}" \
    --docs-table "${DOCS}" \
    --bm25-index-regclass "${BM25_INDEX}" \
    --payload-relation "${PAYLOAD}" \
    --artifact-dir "${ARTIFACT_DIR}" \
    --semantic-candidate-k 1000 \
    --bm25-candidate-k 1000 \
    --semantic-weight 1.0 \
    --bm25-weight 0.5 \
    --compact-weight 0.5 \
    --protected-head 20 \
    --correction-depth "${CORRECTION_DEPTH}" \
    --limit-queries "${LIMIT_QUERIES}" \
    --top-k 100 \
    --output-json "${OUTPUT_DIR}/summary.json" \
    --output-md "${OUTPUT_DIR}/summary.md"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
