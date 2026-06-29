#!/usr/bin/env bash
set -Eeuo pipefail

# Qa M7 Stage2 B7c no-training feature policy simulation.
# CPU audit only. Does not train and does not touch checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
B7B_ROOT="${B7B_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b7b-score-fusion-feature-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b7c-feature-policy-sim-v1}"

SESSION="${SESSION:-ii42_qa_m7_stage2_b7c_feature_policy_sim_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
FORCE="${FORCE:-0}"

QUERY_FEATURE_ROWS="${QUERY_FEATURE_ROWS:-${B7B_ROOT}/query_feature_rows.jsonl}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/feature_policy_sim_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/feature_policy_sim_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_m7_feature_policy_sim.py" \
  "${QUERY_FEATURE_ROWS}"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REPO_ROOT="${REPO_ROOT}" \
  B7B_ROOT="${B7B_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  QUERY_FEATURE_ROWS="${QUERY_FEATURE_ROWS}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7 Stage2 B7c feature policy simulation start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "b7b_root=${B7B_ROOT}"
echo "output_root=${OUTPUT_ROOT}"

python3 "${REPO_ROOT}/scripts/research_sae_qa_m7_feature_policy_sim.py" \
  --query-feature-rows "${QUERY_FEATURE_ROWS}" \
  --output-dir "${OUTPUT_ROOT}"

echo "summary=${OUTPUT_ROOT}/feature_policy_sim_summary.json"
echo "report=${OUTPUT_ROOT}/feature_policy_sim_summary.md"
echo "==== QA M7 Stage2 B7c feature policy simulation done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REPO_ROOT='${REPO_ROOT}' B7B_ROOT='${B7B_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' \
SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' QUERY_FEATURE_ROWS='${QUERY_FEATURE_ROWS}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
