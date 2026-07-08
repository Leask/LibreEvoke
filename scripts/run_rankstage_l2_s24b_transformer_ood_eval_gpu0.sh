#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s24b-transformer-ood-q1-package-local20_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s24b_transformer_ood_eval_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s24-transformer-ood-eval-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

HEAD_CHECKPOINT="${HEAD_CHECKPOINT:-}"
OOD_PACKAGE_ROOT="${OOD_PACKAGE_ROOT:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z}"
VALIDATION_ROOT="${VALIDATION_ROOT:-${OOD_PACKAGE_ROOT}/validation/candidate_roots/q1_pplx_gate_dev}"
TEST_ROOT="${TEST_ROOT:-${OOD_PACKAGE_ROOT}/test/candidate_roots/q1_pplx_gate_dev}"

CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
MAX_ROWS="${MAX_ROWS:-0}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-1000}"
BASELINE_LABEL="${BASELINE_LABEL:-m6e_atom}"
SEED="${SEED:-42520}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if [[ -z "${HEAD_CHECKPOINT}" ]]; then
  echo "set HEAD_CHECKPOINT to an S24 atom transformer checkpoint" >&2
  exit 1
fi

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${HEAD_CHECKPOINT}" \
  "${VALIDATION_ROOT}/candidate_rows.jsonl" \
  "${VALIDATION_ROOT}/queries.jsonl" \
  "${VALIDATION_ROOT}/documents.jsonl" \
  "${TEST_ROOT}/candidate_rows.jsonl" \
  "${TEST_ROOT}/queries.jsonl" \
  "${TEST_ROOT}/documents.jsonl" \
  "${REPO_ROOT}/scripts/eval_rankstage_l2_atom_transformer_reranker.py"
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
echo "==== RankStage-L2 S24b transformer OOD eval start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "validation_root=${VALIDATION_ROOT}"
echo "test_root=${TEST_ROOT}"
echo "head_checkpoint=${HEAD_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} eval_batch_size=${EVAL_BATCH_SIZE} max_rows=${MAX_ROWS}"
echo "baseline_label=${BASELINE_LABEL}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

container="${SESSION_NAME}_eval"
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
  python3 scripts/eval_rankstage_l2_atom_transformer_reranker.py \\
    --head-checkpoint "${HEAD_CHECKPOINT}" \\
    --candidate-root "${VALIDATION_ROOT}" \\
    --candidate-root "${TEST_ROOT}" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --max-rows "${MAX_ROWS}" \\
    --baseline-label "${BASELINE_LABEL}" \\
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \\
    --seed "${SEED}" \\
    --device cuda

echo "==== RankStage-L2 S24b transformer OOD eval done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
