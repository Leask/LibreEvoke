#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s22-ood-q1-package-local20-head-eval_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s22_ood_head_eval_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s22-ood-head-eval-v2/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

HEAD_A_CHECKPOINT="${HEAD_A_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s21a-atom-head-v1/ii42-rankstage-l2-s21a-frozen-atom-linear-head-local20_20260707T010234Z/rankstage_l2_frozen_atom_head_best.pt}"
HEAD_B_CHECKPOINT="${HEAD_B_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s21b-atom-head-v1/ii42-rankstage-l2-s21b-frozen-atom-diag-head-local20_20260707T011207Z/rankstage_l2_frozen_atom_head_best.pt}"

OOD_PACKAGE_ROOT="${OOD_PACKAGE_ROOT:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z}"
VALIDATION_ROOT="${VALIDATION_ROOT:-${OOD_PACKAGE_ROOT}/validation/candidate_roots/q1_pplx_gate_dev}"
TEST_ROOT="${TEST_ROOT:-${OOD_PACKAGE_ROOT}/test/candidate_roots/q1_pplx_gate_dev}"

CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
MAX_ROWS="${MAX_ROWS:-0}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-1000}"
SEED="${SEED:-42300}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${HEAD_A_CHECKPOINT}" \
  "${HEAD_B_CHECKPOINT}" \
  "${VALIDATION_ROOT}/candidate_rows.jsonl" \
  "${VALIDATION_ROOT}/queries.jsonl" \
  "${VALIDATION_ROOT}/documents.jsonl" \
  "${TEST_ROOT}/candidate_rows.jsonl" \
  "${TEST_ROOT}/queries.jsonl" \
  "${TEST_ROOT}/documents.jsonl"
do
  if [[ ! -e "${path}" ]]; then
    echo "missing required input: ${path}" >&2
    exit 1
  fi
done

cat > "${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail
mkdir -p "${OUTPUT_ROOT}"
echo "==== RankStage-L2 S22 OOD frozen atom head eval start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "validation_root=${VALIDATION_ROOT}"
echo "test_root=${TEST_ROOT}"
echo "head_a_checkpoint=${HEAD_A_CHECKPOINT}"
echo "head_b_checkpoint=${HEAD_B_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} eval_batch_size=${EVAL_BATCH_SIZE} max_rows=${MAX_ROWS}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

docker rm -f "${SESSION_NAME}_eval" >/dev/null 2>&1 || true
docker run --rm \\
  --name "${SESSION_NAME}_eval" \\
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
  python3 scripts/eval_rankstage_l2_frozen_atom_head.py \\
    --head-checkpoint "${HEAD_A_CHECKPOINT}" \\
    --head-checkpoint "${HEAD_B_CHECKPOINT}" \\
    --candidate-root "${VALIDATION_ROOT}" \\
    --candidate-root "${TEST_ROOT}" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --max-rows "${MAX_ROWS}" \\
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \\
    --seed "${SEED}" \\
    --device cuda

echo "==== RankStage-L2 S22 OOD frozen atom head eval done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
