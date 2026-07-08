#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s66-semantic-mix_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s66_semantic_mix_${RUN_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${OUTPUT_DIR}/${RUN_NAME}/candidate_roots/semantic_train_mix}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

Q1_TRAIN_ROOT="${Q1_TRAIN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_train_pplx_candidate_root_h160_clean}"
P15_TRAIN_ROOT="${P15_TRAIN_ROOT:-${RUNS_ROOT}/rankstage-l2-s26-full-data-v1/ii42-rankstage-l2-s26a-clean-id-full-data-conservative_20260707T044042Z/candidate_roots/p15_train_all_local20}"
PSEUDO_TRAIN_ROOT="${PSEUDO_TRAIN_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-bm25free-balanced-full-v1/data/ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z/candidate_roots/mixed7_train_balanced_full_bm25free}"

CANDIDATE_K="${CANDIDATE_K:-20}"
SEED="${SEED:-43310}"
SOURCE_PREFIX="${SOURCE_PREFIX:-rankstage_l2_s66_semantic_mix}"
Q1_HUMAN_PRESERVE_CAP="${Q1_HUMAN_PRESERVE_CAP:-1800}"
Q1_WEAK_PRESERVE_CAP="${Q1_WEAK_PRESERVE_CAP:-600}"
Q1_HUMAN_RESCUE_CAP="${Q1_HUMAN_RESCUE_CAP:-800}"
P15_PRESERVE_CAP="${P15_PRESERVE_CAP:-2000}"
P15_RESCUE_CAP="${P15_RESCUE_CAP:-1000}"
P15_REORDER_CAP="${P15_REORDER_CAP:-500}"
PSEUDO_PRESERVE_CAP="${PSEUDO_PRESERVE_CAP:-1200}"
PSEUDO_RESCUE_CAP="${PSEUDO_RESCUE_CAP:-2500}"
QREL_ROW_WEIGHT="${QREL_ROW_WEIGHT:-1.25}"
PSEUDO_ROW_WEIGHT="${PSEUDO_ROW_WEIGHT:-0.75}"

mkdir -p "${LOG_ROOT}" "${OUTPUT_DIR}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/candidate_rows.jsonl" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/candidate_rows.jsonl" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for root in "${Q1_TRAIN_ROOT}" "${P15_TRAIN_ROOT}" "${PSEUDO_TRAIN_ROOT}"; do
  for name in candidate_rows.jsonl queries.jsonl documents.jsonl; do
    if [[ ! -s "${root}/${name}" ]]; then
      echo "missing input: ${root}/${name}" >&2
      exit 1
    fi
  done
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== RankStage-L2 S66 semantic train mix build start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "output_root=${OUTPUT_ROOT}"
echo "q1_train_root=${Q1_TRAIN_ROOT}"
echo "p15_train_root=${P15_TRAIN_ROOT}"
echo "pseudo_train_root=${PSEUDO_TRAIN_ROOT}"
echo "caps=q1_human_preserve:${Q1_HUMAN_PRESERVE_CAP} q1_weak_preserve:${Q1_WEAK_PRESERVE_CAP} q1_human_rescue:${Q1_HUMAN_RESCUE_CAP} p15_preserve:${P15_PRESERVE_CAP} p15_rescue:${P15_RESCUE_CAP} p15_reorder:${P15_REORDER_CAP} pseudo_preserve:${PSEUDO_PRESERVE_CAP} pseudo_rescue:${PSEUDO_RESCUE_CAP}"
echo "weights=qrel:${QREL_ROW_WEIGHT} pseudo:${PSEUDO_ROW_WEIGHT}"
echo "log_path=${LOG_PATH}"

cd "${REPO_ROOT}"
python3 scripts/build_rankstage_l2_semantic_train_mix.py \\
  --q1-train-root "${Q1_TRAIN_ROOT}" \\
  --p15-train-root "${P15_TRAIN_ROOT}" \\
  --pseudo-train-root "${PSEUDO_TRAIN_ROOT}" \\
  --output-dir "${OUTPUT_DIR}" \\
  --run-name "${RUN_NAME}" \\
  --candidate-k "${CANDIDATE_K}" \\
  --seed "${SEED}" \\
  --source-prefix "${SOURCE_PREFIX}" \\
  --q1-human-preserve-cap "${Q1_HUMAN_PRESERVE_CAP}" \\
  --q1-weak-preserve-cap "${Q1_WEAK_PRESERVE_CAP}" \\
  --q1-human-rescue-cap "${Q1_HUMAN_RESCUE_CAP}" \\
  --p15-preserve-cap "${P15_PRESERVE_CAP}" \\
  --p15-rescue-cap "${P15_RESCUE_CAP}" \\
  --p15-reorder-cap "${P15_REORDER_CAP}" \\
  --pseudo-preserve-cap "${PSEUDO_PRESERVE_CAP}" \\
  --pseudo-rescue-cap "${PSEUDO_RESCUE_CAP}" \\
  --qrel-row-weight "${QREL_ROW_WEIGHT}" \\
  --pseudo-row-weight "${PSEUDO_ROW_WEIGHT}"

echo "==== RankStage-L2 S66 semantic train mix build done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
