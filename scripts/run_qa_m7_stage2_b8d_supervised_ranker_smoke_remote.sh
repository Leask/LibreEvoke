#!/usr/bin/env bash
set -Eeuo pipefail

# QA M7 Stage2 B8d1 supervised ranker smoke.
# CPU training/eval only. Does not touch checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
B8_ROOT="${B8_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b8-feature-table-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b8d-supervised-ranker-smoke-v1}"

SESSION="${SESSION:-ii42_qa_m7_stage2_b8d_supervised_ranker_smoke_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
FORCE="${FORCE:-0}"

FEATURE_TABLE="${FEATURE_TABLE:-${B8_ROOT}/b8_candidate_feature_table.tsv.gz}"
BALANCED_QUERY_MANIFEST="${BALANCED_QUERY_MANIFEST:-${B8_ROOT}/b8_query_split_manifest_balanced.tsv}"
EPOCHS="${EPOCHS:-2}"
LR="${LR:-0.05}"
L2="${L2:-0.00001}"
NEGATIVES_PER_POSITIVE="${NEGATIVES_PER_POSITIVE:-32}"
NOHARM_TRAIN_WEIGHT="${NOHARM_TRAIN_WEIGHT:-1.25}"
LOSS_PENALTY="${LOSS_PENALTY:-0.10}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/supervised_ranker_smoke_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/supervised_ranker_smoke_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_m7_b8d_supervised_ranker_smoke.py" \
  "${FEATURE_TABLE}" \
  "${BALANCED_QUERY_MANIFEST}"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REPO_ROOT="${REPO_ROOT}" \
  B8_ROOT="${B8_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  FEATURE_TABLE="${FEATURE_TABLE}" \
  BALANCED_QUERY_MANIFEST="${BALANCED_QUERY_MANIFEST}" \
  EPOCHS="${EPOCHS}" \
  LR="${LR}" \
  L2="${L2}" \
  NEGATIVES_PER_POSITIVE="${NEGATIVES_PER_POSITIVE}" \
  NOHARM_TRAIN_WEIGHT="${NOHARM_TRAIN_WEIGHT}" \
  LOSS_PENALTY="${LOSS_PENALTY}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7 Stage2 B8d1 supervised ranker smoke start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "b8_root=${B8_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "feature_table=${FEATURE_TABLE}"
echo "balanced_query_manifest=${BALANCED_QUERY_MANIFEST}"
echo "epochs=${EPOCHS}"
echo "lr=${LR}"
echo "l2=${L2}"
echo "negatives_per_positive=${NEGATIVES_PER_POSITIVE}"
echo "noharm_train_weight=${NOHARM_TRAIN_WEIGHT}"
echo "loss_penalty=${LOSS_PENALTY}"

python3 "${REPO_ROOT}/scripts/research_sae_qa_m7_b8d_supervised_ranker_smoke.py" \
  --feature-table "${FEATURE_TABLE}" \
  --balanced-query-manifest "${BALANCED_QUERY_MANIFEST}" \
  --output-dir "${OUTPUT_ROOT}" \
  --epochs "${EPOCHS}" \
  --lr "${LR}" \
  --l2 "${L2}" \
  --negatives-per-positive "${NEGATIVES_PER_POSITIVE}" \
  --noharm-train-weight "${NOHARM_TRAIN_WEIGHT}" \
  --loss-penalty "${LOSS_PENALTY}"

echo "summary=${OUTPUT_ROOT}/supervised_ranker_smoke_summary.json"
echo "report=${OUTPUT_ROOT}/supervised_ranker_smoke_summary.md"
echo "==== QA M7 Stage2 B8d1 supervised ranker smoke done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REPO_ROOT='${REPO_ROOT}' B8_ROOT='${B8_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' \
SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' FEATURE_TABLE='${FEATURE_TABLE}' \
BALANCED_QUERY_MANIFEST='${BALANCED_QUERY_MANIFEST}' EPOCHS='${EPOCHS}' LR='${LR}' \
L2='${L2}' NEGATIVES_PER_POSITIVE='${NEGATIVES_PER_POSITIVE}' \
NOHARM_TRAIN_WEIGHT='${NOHARM_TRAIN_WEIGHT}' LOSS_PENALTY='${LOSS_PENALTY}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
