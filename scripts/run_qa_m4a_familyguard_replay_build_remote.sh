#!/usr/bin/env bash
set -Eeuo pipefail

# Build a family-guarded replay training root for the low-cost M4a probe.
# This reuses existing embeddings and candidate rows; it does not regenerate
# embeddings.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
BASE_ROOT="${BASE_ROOT:-${RUNS_ROOT}/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m4a-familyguard-replay-v1/data/train_weighted}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
SESSION="${SESSION:-ii42_qa_m4a_familyguard_replay_build_v1}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
SEED="${SEED:-42625}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '$(dirname "${OUTPUT_ROOT}")'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/family_guard_replay_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/family_guard_replay_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_build_family_guard_replay_root.py" \
  "${BASE_ROOT}/candidate_rows.jsonl" \
  "${BASE_ROOT}/documents.jsonl" \
  "${BASE_ROOT}/queries.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REPO_ROOT="${REPO_ROOT}" \
  BASE_ROOT="${BASE_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  SEED="${SEED}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M4a familyguard replay build start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "base_root=${BASE_ROOT}"
echo "output_root=${OUTPUT_ROOT}"

if [[ "${FORCE}" == "1" ]]; then
  mkdir -p "${OUTPUT_ROOT}"
else
  mkdir -p "${OUTPUT_ROOT}"
fi

cd "${REPO_ROOT}"
python3 scripts/research_sae_qa_build_family_guard_replay_root.py \
  --base-root "${BASE_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --seed "${SEED}" \
  --split train \
  --row-weight-cap 8.0 \
  --boost scidocs=4.0 \
  --boost cqadupstack=2.0 \
  --boost climate-fever=1.5 \
  --boost nfcorpus=1.5 \
  --boost fiqa=1.4 \
  --boost hotpotqa=1.15 \
  --duplicate scidocs=7:0 \
  --duplicate cqadupstack=1:20 \
  --duplicate climate-fever=1:20:2000 \
  --duplicate nfcorpus=1:20:1500 \
  --duplicate fiqa=1:20:2500 \
  --note "M4a low-cost family guard replay: preserve q128/d256 capacity, boost/duplicate recall-regression families for fixedcov objective."

echo "==== QA M4a familyguard replay build done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION:-ii42_qa_m4a_familyguard_replay_build_v1}" "bash '${HOST_SCRIPT}' >'${LOG_PATH}' 2>&1"
REMOTE

echo "started session=${SESSION}"
echo "log=${LOG_PATH}"
echo "output=${OUTPUT_ROOT}"
