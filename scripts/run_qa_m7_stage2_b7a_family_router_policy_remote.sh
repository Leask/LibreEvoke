#!/usr/bin/env bash
set -Eeuo pipefail

# Qa M7 Stage2 B7a no-training family guard/router policy audit.
# CPU audit only. Does not train and does not touch checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
B6_ROOT="${B6_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b6-family-noharm-audit-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b7a-family-router-policy-v1}"

SESSION="${SESSION:-ii42_qa_m7_stage2_b7a_family_router_policy_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
KS="${KS:-20,50,100,200,400,800}"
FORCE="${FORCE:-0}"

PAIRED_QUERY_OUTCOMES="${PAIRED_QUERY_OUTCOMES:-${B6_ROOT}/paired_query_outcomes.jsonl}"
FAMILY_SUMMARY="${FAMILY_SUMMARY:-${B6_ROOT}/family_noharm_summary.tsv}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/policy_audit_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/policy_audit_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_m7_family_router_policy_audit.py" \
  "${PAIRED_QUERY_OUTCOMES}" \
  "${FAMILY_SUMMARY}"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REPO_ROOT="${REPO_ROOT}" \
  B6_ROOT="${B6_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  KS="${KS}" \
  PAIRED_QUERY_OUTCOMES="${PAIRED_QUERY_OUTCOMES}" \
  FAMILY_SUMMARY="${FAMILY_SUMMARY}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7 Stage2 B7a family router policy audit start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "b6_root=${B6_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "ks=${KS}"

python3 "${REPO_ROOT}/scripts/research_sae_qa_m7_family_router_policy_audit.py" \
  --paired-query-outcomes "${PAIRED_QUERY_OUTCOMES}" \
  --family-summary "${FAMILY_SUMMARY}" \
  --output-dir "${OUTPUT_ROOT}" \
  --ks "${KS}" \
  --ranker bm25_scores \
  --budget B200 \
  --budget B400 \
  --budget B800

echo "summary=${OUTPUT_ROOT}/policy_audit_summary.json"
echo "report=${OUTPUT_ROOT}/policy_audit_summary.md"
echo "==== QA M7 Stage2 B7a family router policy audit done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REPO_ROOT='${REPO_ROOT}' B6_ROOT='${B6_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' \
SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' KS='${KS}' \
PAIRED_QUERY_OUTCOMES='${PAIRED_QUERY_OUTCOMES}' FAMILY_SUMMARY='${FAMILY_SUMMARY}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
