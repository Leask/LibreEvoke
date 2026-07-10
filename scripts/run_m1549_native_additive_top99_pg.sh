#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
RUN_NAME="${RUN_NAME:-m1549a-native-heavy2-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/${RUN_NAME}}"
DATASETS="${DATASETS:-climate-fever,dbpedia-entity}"

if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1549 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

"${PYTHON}" scripts/evaluate_m1549_native_additive_top99_pg.py \
    --dsn "${DSN:-dbname=postgres}" \
    --schema "${SCHEMA:-ii42_beir15}" \
    --datasets "${DATASETS}" \
    --output-dir "${OUTPUT_DIR}" \
    --limit-queries "${LIMIT_QUERIES:-0}" \
    --progress-every "${PROGRESS_EVERY:-250}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
