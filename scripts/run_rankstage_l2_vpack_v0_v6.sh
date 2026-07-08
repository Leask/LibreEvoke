#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-vpack-v0-v6_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_vpack_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

REGISTRY="${REGISTRY:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s60-rootcause-audit_20260708T1620Z/ood_root_cause_registry.jsonl}"
CANDIDATE_K="${CANDIDATE_K:-20}"
PACK_ROW_CAP="${PACK_ROW_CAP:-400}"
PER_SOURCE_CAP="${PER_SOURCE_CAP:-80}"
PER_BUCKET_CAP="${PER_BUCKET_CAP:-80}"
SEED="${SEED:-42910}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/validation_pack_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/validation_pack_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${REGISTRY}" \
  "${REPO_ROOT}/scripts/build_rankstage_l2_validation_pack.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

mkdir -p "${OUTPUT_ROOT}"
echo "==== RankStage-L2 VPack V0-V6 start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "registry=${REGISTRY}"
echo "candidate_k=${CANDIDATE_K}"
echo "pack_row_cap=${PACK_ROW_CAP}"
echo "per_source_cap=${PER_SOURCE_CAP}"
echo "per_bucket_cap=${PER_BUCKET_CAP}"
echo "log_path=${LOG_PATH}"

cd "${REPO_ROOT}"
python3 scripts/build_rankstage_l2_validation_pack.py \\
  --registry "${REGISTRY}" \\
  --output-dir "${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2" \\
  --run-name "${RUN_NAME}" \\
  --candidate-k "${CANDIDATE_K}" \\
  --pack-row-cap "${PACK_ROW_CAP}" \\
  --per-source-cap "${PER_SOURCE_CAP}" \\
  --per-bucket-cap "${PER_BUCKET_CAP}" \\
  --seed "${SEED}"

echo "==== RankStage-L2 VPack V0-V6 done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
