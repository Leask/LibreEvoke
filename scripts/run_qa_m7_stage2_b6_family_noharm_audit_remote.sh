#!/usr/bin/env bash
set -Eeuo pipefail

# Qa M7 Stage2 B6 family-level no-harm audit for budgeted RRF roots.
# Eval/audit-only CPU task. Does not train and does not touch checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
FULL_CORPUS_ROOT="${FULL_CORPUS_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-full-corpus-union-audit-v1}"
BUDGETED_ROOT="${BUDGETED_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-budgeted-union-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b6-family-noharm-audit-v1}"

SESSION="${SESSION:-ii42_qa_m7_stage2_b6_family_noharm_audit_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
BASELINE_PROFILE="${BASELINE_PROFILE:-m6e}"
KS="${KS:-20,50,100,200,400,800}"
MIN_RISK_QUERIES="${MIN_RISK_QUERIES:-20}"
FORCE="${FORCE:-0}"

PER_QUERY_PROFILES="${PER_QUERY_PROFILES:-${FULL_CORPUS_ROOT}/audit/per_query_profiles.jsonl}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/family_noharm_audit_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/family_noharm_audit_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_m7_family_noharm_audit.py" \
  "${PER_QUERY_PROFILES}" \
  "${BUDGETED_ROOT}/candidate_roots/qa_heldout/B200/candidate_rows.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/qa_heldout/B400/candidate_rows.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/qa_heldout/B800/candidate_rows.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B200/candidate_rows.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B400/candidate_rows.jsonl" \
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
  BASELINE_PROFILE="${BASELINE_PROFILE}" \
  KS="${KS}" \
  MIN_RISK_QUERIES="${MIN_RISK_QUERIES}" \
  PER_QUERY_PROFILES="${PER_QUERY_PROFILES}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7 Stage2 B6 family no-harm audit start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "full_corpus_root=${FULL_CORPUS_ROOT}"
echo "budgeted_root=${BUDGETED_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "baseline_profile=${BASELINE_PROFILE}"
echo "ks=${KS}"
echo "min_risk_queries=${MIN_RISK_QUERIES}"

python3 "${REPO_ROOT}/scripts/research_sae_qa_m7_family_noharm_audit.py" \
  --per-query-profiles "${PER_QUERY_PROFILES}" \
  --baseline-profile "${BASELINE_PROFILE}" \
  --output-dir "${OUTPUT_ROOT}" \
  --ks "${KS}" \
  --min-risk-queries "${MIN_RISK_QUERIES}" \
  --ranker bm25_scores \
  --ranker dense_scores \
  --ranker candidate_order \
  --candidate-root "qa_heldout:B200:${BUDGETED_ROOT}/candidate_roots/qa_heldout/B200" \
  --candidate-root "qa_heldout:B400:${BUDGETED_ROOT}/candidate_roots/qa_heldout/B400" \
  --candidate-root "qa_heldout:B800:${BUDGETED_ROOT}/candidate_roots/qa_heldout/B800" \
  --candidate-root "mix_dev_fullold:B200:${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B200" \
  --candidate-root "mix_dev_fullold:B400:${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B400" \
  --candidate-root "mix_dev_fullold:B800:${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B800"

echo "summary=${OUTPUT_ROOT}/family_noharm_audit_summary.json"
echo "report=${OUTPUT_ROOT}/family_noharm_audit_summary.md"
echo "==== QA M7 Stage2 B6 family no-harm audit done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REPO_ROOT='${REPO_ROOT}' FULL_CORPUS_ROOT='${FULL_CORPUS_ROOT}' \
BUDGETED_ROOT='${BUDGETED_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' SESSION='${SESSION}' \
LOG_PATH='${LOG_PATH}' BASELINE_PROFILE='${BASELINE_PROFILE}' KS='${KS}' \
MIN_RISK_QUERIES='${MIN_RISK_QUERIES}' PER_QUERY_PROFILES='${PER_QUERY_PROFILES}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
