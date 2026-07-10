#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
RUN_NAME="${RUN_NAME:-m1547a-native-official3-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/${RUN_NAME}}"
DATASETS="${DATASETS:-nfcorpus,scifact,fiqa}"
CLEARML_ARGS=()

if [[ "${ENABLE_CLEARML:-0}" != "1" ]]; then
    CLEARML_ARGS+=(--disable-clearml)
fi

if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1547 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

"${PYTHON}" scripts/evaluate_m1547_native_exact_hybrid_pg.py \
    --dsn "${DSN:-dbname=postgres}" \
    --schema "${SCHEMA:-ii42_beir15}" \
    --datasets "${DATASETS}" \
    --output-dir "${OUTPUT_DIR}" \
    --limit-queries "${LIMIT_QUERIES:-0}" \
    --progress-every "${PROGRESS_EVERY:-100}" \
    --clearml-project "${CLEARML_PROJECT:-II42/M1547}" \
    --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    "${CLEARML_ARGS[@]}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
