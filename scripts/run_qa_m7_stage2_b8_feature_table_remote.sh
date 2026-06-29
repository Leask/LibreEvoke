#!/usr/bin/env bash
set -Eeuo pipefail

# Qa M7 Stage2 B8 feature table + split manifest.
# CPU precompute only. Does not train and does not touch checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
FULL_CORPUS_ROOT="${FULL_CORPUS_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-full-corpus-union-audit-v1}"
BUDGETED_ROOT="${BUDGETED_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-budgeted-union-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b8-feature-table-v1}"

SESSION="${SESSION:-ii42_qa_m7_stage2_b8_feature_table_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
FORCE="${FORCE:-0}"
MAX_CANDIDATES_PER_QUERY="${MAX_CANDIDATES_PER_QUERY:-0}"

PER_QUERY_PROFILES="${PER_QUERY_PROFILES:-${FULL_CORPUS_ROOT}/audit/per_query_profiles.jsonl}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/b8_feature_table_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/b8_feature_table_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_m7_b8_feature_table.py" \
  "${PER_QUERY_PROFILES}" \
  "${FULL_CORPUS_ROOT}/rankings/qa_heldout/m6e/m110_full_corpus_rankings.jsonl" \
  "${FULL_CORPUS_ROOT}/rankings/qa_heldout/m7f/m110_full_corpus_rankings.jsonl" \
  "${FULL_CORPUS_ROOT}/rankings/qa_heldout/m7i/m110_full_corpus_rankings.jsonl" \
  "${FULL_CORPUS_ROOT}/rankings/mix_dev_fullold/m6e/m110_full_corpus_rankings.jsonl" \
  "${FULL_CORPUS_ROOT}/rankings/mix_dev_fullold/m7f/m110_full_corpus_rankings.jsonl" \
  "${FULL_CORPUS_ROOT}/rankings/mix_dev_fullold/m7i/m110_full_corpus_rankings.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/qa_heldout/B800/candidate_rows.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B800/candidate_rows.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REPO_ROOT="${REPO_ROOT}" \
  FULL_CORPUS_ROOT="${FULL_CORPUS_ROOT}" \
  BUDGETED_ROOT="${BUDGETED_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  PER_QUERY_PROFILES="${PER_QUERY_PROFILES}" \
  MAX_CANDIDATES_PER_QUERY="${MAX_CANDIDATES_PER_QUERY}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7 Stage2 B8 feature table start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "full_corpus_root=${FULL_CORPUS_ROOT}"
echo "budgeted_root=${BUDGETED_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "max_candidates_per_query=${MAX_CANDIDATES_PER_QUERY}"

python3 "${REPO_ROOT}/scripts/research_sae_qa_m7_b8_feature_table.py" \
  --per-query-profiles "${PER_QUERY_PROFILES}" \
  --output-dir "${OUTPUT_ROOT}" \
  --max-candidates-per-query "${MAX_CANDIDATES_PER_QUERY}" \
  --ranking "m6e:qa_heldout:${FULL_CORPUS_ROOT}/rankings/qa_heldout/m6e/m110_full_corpus_rankings.jsonl" \
  --ranking "m7f:qa_heldout:${FULL_CORPUS_ROOT}/rankings/qa_heldout/m7f/m110_full_corpus_rankings.jsonl" \
  --ranking "m7i:qa_heldout:${FULL_CORPUS_ROOT}/rankings/qa_heldout/m7i/m110_full_corpus_rankings.jsonl" \
  --ranking "m6e:mix_dev_fullold:${FULL_CORPUS_ROOT}/rankings/mix_dev_fullold/m6e/m110_full_corpus_rankings.jsonl" \
  --ranking "m7f:mix_dev_fullold:${FULL_CORPUS_ROOT}/rankings/mix_dev_fullold/m7f/m110_full_corpus_rankings.jsonl" \
  --ranking "m7i:mix_dev_fullold:${FULL_CORPUS_ROOT}/rankings/mix_dev_fullold/m7i/m110_full_corpus_rankings.jsonl" \
  --candidate-root "qa_heldout:B800:${BUDGETED_ROOT}/candidate_roots/qa_heldout/B800" \
  --candidate-root "mix_dev_fullold:B800:${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B800"

echo "summary=${OUTPUT_ROOT}/b8_feature_table_summary.json"
echo "report=${OUTPUT_ROOT}/b8_feature_table_summary.md"
echo "==== QA M7 Stage2 B8 feature table done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REPO_ROOT='${REPO_ROOT}' FULL_CORPUS_ROOT='${FULL_CORPUS_ROOT}' \
BUDGETED_ROOT='${BUDGETED_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' SESSION='${SESSION}' \
LOG_PATH='${LOG_PATH}' PER_QUERY_PROFILES='${PER_QUERY_PROFILES}' \
MAX_CANDIDATES_PER_QUERY='${MAX_CANDIDATES_PER_QUERY}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
