#!/usr/bin/env bash
set -Eeuo pipefail

# Build M7f anchor-preserving union recall-memory root:
# base rows + old M6a/M5e memory replay + M7c new memory replay.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"

BASE_ROOT="${BASE_ROOT:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/train}"
OLD_MEMORY_ROOT="${OLD_MEMORY_ROOT:-${RUNS_ROOT}/ii42-qa-m5e-recall-only-hardneg-v1/data/train_weighted}"
NEW_MEMORY_ROOT="${NEW_MEMORY_ROOT:-${RUNS_ROOT}/ii42-qa-m7c-m6e-recall-only-hardneg-v1/data/train_weighted}"
OLD_MEMORY_TARGET_ROWS="${OLD_MEMORY_TARGET_ROWS:-12000}"
NEW_MEMORY_TARGET_ROWS="${NEW_MEMORY_TARGET_ROWS:-4000}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7f-anchor-union-recall-memory-v1/data/train_weighted}"
MEMORY_ROW_WEIGHT="${MEMORY_ROW_WEIGHT:-6.0}"
OLD_MEMORY_ROW_WEIGHT="${OLD_MEMORY_ROW_WEIGHT:-${MEMORY_ROW_WEIGHT}}"
NEW_MEMORY_ROW_WEIGHT="${NEW_MEMORY_ROW_WEIGHT:-${MEMORY_ROW_WEIGHT}}"
NOTE="${NOTE:-M7f_anchor_union_base_plus_old12000_new4000}"
SESSION="${SESSION:-ii42_qa_m7f_anchor_union_recall_memory_build_v1}"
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
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/union_recall_memory_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/union_recall_memory_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_build_union_recall_memory_root.py" \
  "${BASE_ROOT}/candidate_rows.jsonl" \
  "${BASE_ROOT}/documents.jsonl" \
  "${BASE_ROOT}/queries.jsonl" \
  "${OLD_MEMORY_ROOT}/candidate_rows.jsonl" \
  "${NEW_MEMORY_ROOT}/candidate_rows.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REPO_ROOT="${REPO_ROOT}" \
  BASE_ROOT="${BASE_ROOT}" \
  OLD_MEMORY_ROOT="${OLD_MEMORY_ROOT}" \
  NEW_MEMORY_ROOT="${NEW_MEMORY_ROOT}" \
  OLD_MEMORY_TARGET_ROWS="${OLD_MEMORY_TARGET_ROWS}" \
  NEW_MEMORY_TARGET_ROWS="${NEW_MEMORY_TARGET_ROWS}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  MEMORY_ROW_WEIGHT="${MEMORY_ROW_WEIGHT}" \
  OLD_MEMORY_ROW_WEIGHT="${OLD_MEMORY_ROW_WEIGHT}" \
  NEW_MEMORY_ROW_WEIGHT="${NEW_MEMORY_ROW_WEIGHT}" \
  NOTE="${NOTE}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7f anchor-union recall-memory build start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "base_root=${BASE_ROOT}"
echo "old_memory_root=${OLD_MEMORY_ROOT}"
echo "old_memory_target_rows=${OLD_MEMORY_TARGET_ROWS}"
echo "new_memory_root=${NEW_MEMORY_ROOT}"
echo "new_memory_target_rows=${NEW_MEMORY_TARGET_ROWS}"
echo "output_root=${OUTPUT_ROOT}"
echo "memory_row_weight=${MEMORY_ROW_WEIGHT}"
echo "old_memory_row_weight=${OLD_MEMORY_ROW_WEIGHT}"
echo "new_memory_row_weight=${NEW_MEMORY_ROW_WEIGHT}"

if [[ "${FORCE}" == "1" ]]; then
  rm -f "${OUTPUT_ROOT}/union_recall_memory_summary.json"
fi

python3 "${REPO_ROOT}/scripts/research_sae_qa_build_union_recall_memory_root.py" \
  --base-root "${BASE_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --memory-source "old_m6a_m5e,${OLD_MEMORY_TARGET_ROWS},${OLD_MEMORY_ROOT},${OLD_MEMORY_ROW_WEIGHT}" \
  --memory-source "m7c_new,${NEW_MEMORY_TARGET_ROWS},${NEW_MEMORY_ROOT},${NEW_MEMORY_ROW_WEIGHT}" \
  --memory-row-weight "${MEMORY_ROW_WEIGHT}" \
  --seed 42625 \
  --note "${NOTE}"

echo "==== QA M7f anchor-union recall-memory build done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REPO_ROOT='${REPO_ROOT}' BASE_ROOT='${BASE_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' \
OLD_MEMORY_ROOT='${OLD_MEMORY_ROOT}' NEW_MEMORY_ROOT='${NEW_MEMORY_ROOT}' \
OLD_MEMORY_TARGET_ROWS='${OLD_MEMORY_TARGET_ROWS}' NEW_MEMORY_TARGET_ROWS='${NEW_MEMORY_TARGET_ROWS}' \
MEMORY_ROW_WEIGHT='${MEMORY_ROW_WEIGHT}' OLD_MEMORY_ROW_WEIGHT='${OLD_MEMORY_ROW_WEIGHT}' \
NEW_MEMORY_ROW_WEIGHT='${NEW_MEMORY_ROW_WEIGHT}' NOTE='${NOTE}' FORCE='${FORCE}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started tmux=${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
