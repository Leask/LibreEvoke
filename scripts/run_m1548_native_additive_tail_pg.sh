#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
RUN_NAME="${RUN_NAME:-m1548a-native-official7-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/${RUN_NAME}}"
DATASETS="${DATASETS:-nfcorpus,scifact,fiqa,arguana,scidocs,trec-covid,webis-touche2020}"
POLICY_ARGS=()

if [[ "${SELECTED_ONLY:-0}" == "1" ]]; then
    POLICY_ARGS+=(--selected-only)
fi

if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1548 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

"${PYTHON}" scripts/evaluate_m1548_native_additive_tail_pg.py \
    --dsn "${DSN:-dbname=postgres}" \
    --schema "${SCHEMA:-ii42_beir15}" \
    --datasets "${DATASETS}" \
    --output-dir "${OUTPUT_DIR}" \
    --limit-queries "${LIMIT_QUERIES:-0}" \
    --progress-every "${PROGRESS_EVERY:-250}" \
    "${POLICY_ARGS[@]}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
