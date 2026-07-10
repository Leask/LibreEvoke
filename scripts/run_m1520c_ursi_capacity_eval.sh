#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m1520-ursi-v1}"
PYTHON="${PYTHON:-python3}"
DATASETS="${DATASETS:-nfcorpus scifact fiqa}"
LOG="${LOG:-${RUN_DIR}/m1520c/eval.log}"
EXIT_STATUS="${EXIT_STATUS:-${RUN_DIR}/m1520c/eval.exit}"
SUMMARY_JSON="${SUMMARY_JSON:-${RUN_DIR}/m1520c/capacity-gate.json}"
SUMMARY_REPORT="${SUMMARY_REPORT:-${RUN_DIR}/m1520c/capacity-gate.md}"

if [[ -e "${LOG}" || -e "${EXIT_STATUS}" || \
      -e "${SUMMARY_JSON}" || -e "${SUMMARY_REPORT}" ]]; then
    echo 'Refusing to overwrite an existing M1520C evaluation.' >&2
    exit 2
fi

read -r -a dataset_array <<< "${DATASETS}"
set +e
(
    set -e
    for dataset in "${dataset_array[@]}"; do
        dataset_root="${RUN_DIR}/m1520c/${dataset}"
        reference_root="${RUN_DIR}/references/${dataset}"
        "${PYTHON}" \
            "${RUN_DIR}/src/audit_m1520_ursi_posting_surface.py" \
            --documents "${dataset_root}/documents.jsonl" \
            --queries "${dataset_root}/queries.jsonl" \
            --output "${dataset_root}/surface.json" \
            --qrels "${reference_root}/quality_qrels.json" \
            --bm25-rankings "${reference_root}/bm25_rankings.jsonl" \
            --dense-rankings "${reference_root}/dense_rankings.jsonl" \
            --beir15-dataset "${dataset}" \
            --document-k 96 \
            --query-k 24 \
            --candidate-k 1000 \
            --vocabulary-size 32768
    done
    "${PYTHON}" "${RUN_DIR}/src/summarize_m1520c_ursi_capacity.py" \
        --run-root "${RUN_DIR}" \
        --datasets "${dataset_array[@]}" \
        --output-json "${SUMMARY_JSON}" \
        --output-report "${SUMMARY_REPORT}"
) 2>&1 | tee "${LOG}"
status="${PIPESTATUS[0]}"
set -e
printf '%s\n' "${status}" > "${EXIT_STATUS}"
exit "${status}"
