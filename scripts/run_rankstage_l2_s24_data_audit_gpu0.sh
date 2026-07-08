#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s24-data-audit-m6e-step4000-local20_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s24_data_audit_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s24-data-audit-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

SOURCE_RUN_ROOT="${SOURCE_RUN_ROOT:-${RUNS_ROOT}/rankstage-l2-s20-atom-v1/ii42-rankstage-l2-s20a-atom-local20-qwen4-b2recall020-smoke_20260707T002859Z}"
TRAIN_ROOT="${TRAIN_ROOT:-${SOURCE_RUN_ROOT}/candidate_roots/train_local20}"
VALIDATION_ROOT="${VALIDATION_ROOT:-${SOURCE_RUN_ROOT}/candidate_roots/validation_local20}"
TEST_ROOT="${TEST_ROOT:-${SOURCE_RUN_ROOT}/candidate_roots/test_local20}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
MAX_ROWS="${MAX_ROWS:-0}"
SEED="${SEED:-42400}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/rankstage_l2_s24_data_ledger.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/rankstage_l2_s24_data_ledger.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${TRAIN_ROOT}/candidate_rows.jsonl" \
  "${TRAIN_ROOT}/queries.jsonl" \
  "${TRAIN_ROOT}/documents.jsonl" \
  "${VALIDATION_ROOT}/candidate_rows.jsonl" \
  "${VALIDATION_ROOT}/queries.jsonl" \
  "${VALIDATION_ROOT}/documents.jsonl" \
  "${TEST_ROOT}/candidate_rows.jsonl" \
  "${TEST_ROOT}/queries.jsonl" \
  "${TEST_ROOT}/documents.jsonl" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/audit_rankstage_l2_atom_transformer_data.py"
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
echo "==== RankStage-L2 S24.0 data audit start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "source_run_root=${SOURCE_RUN_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "train_root=${TRAIN_ROOT}"
echo "validation_root=${VALIDATION_ROOT}"
echo "test_root=${TEST_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} eval_batch_size=${EVAL_BATCH_SIZE} max_rows=${MAX_ROWS}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

container="${SESSION_NAME}_audit"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${container}" \\
  --gpus "device=0" \\
  --shm-size 8g \\
  --ipc=host \\
  --ulimit memlock=-1 \\
  --ulimit stack=67108864 \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=0 \\
  -e PYTHONUNBUFFERED=1 \\
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -w "${REPO_ROOT}" \\
  "${IMAGE}" \\
  python3 scripts/audit_rankstage_l2_atom_transformer_data.py \\
    --candidate-root "${TRAIN_ROOT}" \\
    --candidate-root "${VALIDATION_ROOT}" \\
    --candidate-root "${TEST_ROOT}" \\
    --candidate-label train_local20 \\
    --candidate-label validation_local20 \\
    --candidate-label test_local20 \\
    --init-checkpoint "${INIT_CHECKPOINT}" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --max-rows "${MAX_ROWS}" \\
    --seed "${SEED}" \\
    --device cuda

echo "==== RankStage-L2 S24.0 data audit done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
