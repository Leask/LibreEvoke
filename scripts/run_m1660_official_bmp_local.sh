#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/Users/leask/Documents/II/psql_bm25s_sae}"
DATA_ROOT="${DATA_ROOT:-/Volumes/Betty/Tmp/ii42-m1660-bmp-fiqa}"
VENV="${VENV:-/Volumes/Betty/Tmp/ii42-m1660-bmp-venv-py312}"
RUN_ROOT="${RUN_ROOT:-/Volumes/Betty/Tmp/ii42-m1660-official-bmp-v1}"
RUN_NAME="${RUN_NAME:-m1660a-opensearch-fiqa-source-order-b16-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
INDEX="${INDEX:-${RUN_ROOT}/indexes/fiqa-opensearch-source-b16.bmp}"
FLOAT_REFERENCE="${FLOAT_REFERENCE:-${DATA_ROOT}/m1640-fiqa-float-summary.json}"
ENGINE_PATCH="${ENGINE_PATCH:-${ROOT}/patches/bmp-0.2-exact-topk.patch}"

required=(
    "${ROOT}/scripts/benchmark_m1660_official_bmp.py"
    "${VENV}/bin/python"
    "${DATA_ROOT}/fiqa.documents.npz"
    "${DATA_ROOT}/fiqa.queries.npz"
    "${DATA_ROOT}/fiqa.document_ids.txt"
    "${DATA_ROOT}/fiqa.query_ids.txt"
    "${DATA_ROOT}/fiqa.quality_qrels.json"
    "${FLOAT_REFERENCE}"
    "${ENGINE_PATCH}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1660 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}/summary.json" ]]; then
    printf 'refusing to overwrite M1660 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${OUTPUT_DIR}" "$(dirname "${INDEX}")" "${RUN_ROOT}/logs"
log_path="${RUN_ROOT}/logs/${RUN_NAME}.log"
"${VENV}/bin/python" \
    "${ROOT}/scripts/benchmark_m1660_official_bmp.py" \
    --documents "${DATA_ROOT}/fiqa.documents.npz" \
    --queries "${DATA_ROOT}/fiqa.queries.npz" \
    --document-ids "${DATA_ROOT}/fiqa.document_ids.txt" \
    --query-ids "${DATA_ROOT}/fiqa.query_ids.txt" \
    --qrels "${DATA_ROOT}/fiqa.quality_qrels.json" \
    --float-reference "${FLOAT_REFERENCE}" \
    --engine-patch "${ENGINE_PATCH}" \
    --index "${INDEX}" \
    --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
