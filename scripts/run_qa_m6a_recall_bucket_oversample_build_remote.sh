#!/usr/bin/env bash
set -Eeuo pipefail

# Build M6a oversampled recall bucket root from M5e recall-only mined rows.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"

INPUT_ROOT="${INPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m5e-recall-only-hardneg-v1/data/train_weighted}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m6a-recall-bucket-oversample-v1/data/train_weighted}"
TARGET_MEMORY_ROWS="${TARGET_MEMORY_ROWS:-16000}"
MEMORY_ROW_WEIGHT="${MEMORY_ROW_WEIGHT:-6.0}"
SESSION="${SESSION:-ii42_qa_m6a_recall_bucket_oversample_build_v1}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/oversampled_recall_memory_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/oversampled_recall_memory_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_oversample_recall_memory_root.py" \
  "${INPUT_ROOT}/candidate_rows.jsonl" \
  "${INPUT_ROOT}/documents.jsonl" \
  "${INPUT_ROOT}/queries.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REPO_ROOT="${REPO_ROOT}" \
  INPUT_ROOT="${INPUT_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  TARGET_MEMORY_ROWS="${TARGET_MEMORY_ROWS}" \
  MEMORY_ROW_WEIGHT="${MEMORY_ROW_WEIGHT}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M6a recall bucket oversample build start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "input_root=${INPUT_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "target_memory_rows=${TARGET_MEMORY_ROWS}"
echo "memory_row_weight=${MEMORY_ROW_WEIGHT}"

if [[ "${FORCE}" == "1" ]]; then
  rm -f "${OUTPUT_ROOT}/oversampled_recall_memory_summary.json"
fi

python3 "${REPO_ROOT}/scripts/research_sae_qa_oversample_recall_memory_root.py" \
  --input-root "${INPUT_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --target-memory-rows "${TARGET_MEMORY_ROWS}" \
  --memory-row-weight "${MEMORY_ROW_WEIGHT}" \
  --seed 42625 \
  --note "M6a_recall_bucket_oversample_from_M5e"

echo "==== QA M6a recall bucket oversample build done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REPO_ROOT='${REPO_ROOT}' INPUT_ROOT='${INPUT_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' \
TARGET_MEMORY_ROWS='${TARGET_MEMORY_ROWS}' MEMORY_ROW_WEIGHT='${MEMORY_ROW_WEIGHT}' \
FORCE='${FORCE}' bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started tmux=${SESSION}"
echo "log=${LOG_PATH}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
