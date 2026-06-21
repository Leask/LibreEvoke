#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
LEASK_ROOT="${LEASK_ROOT:-/home/huoju/leask}"
DATA_BANK_DIR="${DATA_BANK_DIR:-${LEASK_ROOT}/runs/ii42-rlt-sae-q1-data-v1}"
BEIR_ROOT="${BEIR_ROOT:-${LEASK_ROOT}/data/beir_official}"
OUTPUT_DIR="${OUTPUT_DIR:-${LEASK_ROOT}/runs/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean}"
LOG_DIR="${LOG_DIR:-${LEASK_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_mined_hard_v1_h160_materialize_clean.log}"

mkdir -p "${LOG_DIR}"

{
  echo "==== Q1 mined-hard H160 clean text-root materialize start $(date -Is) ===="
  echo "repo_root=${REPO_ROOT}"
  echo "data_bank_dir=${DATA_BANK_DIR}"
  echo "beir_root=${BEIR_ROOT}"
  echo "output_dir=${OUTPUT_DIR}"
  echo "candidate_k=160"

  python3 "${REPO_ROOT}/scripts/materialize_rlt_sae_q1_text_candidate_roots.py" \
    --data-bank-dir "${DATA_BANK_DIR}" \
    --beir-root "${BEIR_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --candidate-k 160 \
    --splits train gate_dev heldout

  echo "---- output row counts ----"
  for path in "${OUTPUT_DIR}"/*/candidate_rows.jsonl "${OUTPUT_DIR}"/*/documents.jsonl "${OUTPUT_DIR}"/*/queries.jsonl; do
    [[ -f "${path}" ]] || continue
    printf "%s " "${path}"
    wc -l < "${path}"
  done

  echo "==== Q1 mined-hard H160 clean text-root materialize done $(date -Is) ===="
} > "${LOG_PATH}" 2>&1
