#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${SESSION_NAME:-m160_b2_atom_features_p0d}"
LOG_DIR="${LOG_DIR:-/home/huoju/leask/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/m160_b2_crossing_atom_features_p0d.log}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/huoju/leask/runs/_macro_reports/fixed_b2_trec_crossing_atom_features_20260617}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-1024}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
TOP_ATOMS="${TOP_ATOMS:-8}"

mkdir -p "${LOG_DIR}"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  exit 1
fi

tmux new-session -d -s "${SESSION_NAME}" bash -lc "
  set -euo pipefail
  echo '== start m160 b2 crossing atom features '\"\$(date -Is)\"' ==' | tee -a '${LOG_PATH}'
  echo 'output_dir=${OUTPUT_DIR}' | tee -a '${LOG_PATH}'
  echo 'doc_batch_size=${DOC_BATCH_SIZE} query_batch_size=${QUERY_BATCH_SIZE}' | tee -a '${LOG_PATH}'
  nice -n 10 docker run --rm --gpus all --ipc=host \
    -v /home/huoju:/home/huoju \
    -w /home/huoju/Work/II-42-dev \
    nvcr.io/nvidia/pytorch:26.03-py3 \
    bash -lc 'set -euo pipefail; PYTHONPATH=/home/huoju/Work/II-42-dev/scripts:/home/huoju/leask/diffsae-codex/src python3 scripts/research_sae_m160_b2_crossing_atom_features.py --output-dir \"${OUTPUT_DIR}\" --doc-batch-size \"${DOC_BATCH_SIZE}\" --query-batch-size \"${QUERY_BATCH_SIZE}\" --top-atoms \"${TOP_ATOMS}\"' \
    2>&1 | tee -a '${LOG_PATH}'
  echo '== done m160 b2 crossing atom features '\"\$(date -Is)\"' ==' | tee -a '${LOG_PATH}'
"

echo "session=${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "output_dir=${OUTPUT_DIR}"
