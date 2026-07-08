#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s45-s44b-hidden-gate-q1-closure_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s45_s44b_gate_q1_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

GATE_CHECKPOINT="${GATE_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s44b-hidden-gate-marginm0p0025-s25_20260708T105721Z/hidden_gate_scale0p75_checkpoint.pt}"
OOD_PACKAGE_ROOT="${OOD_PACKAGE_ROOT:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z}"
OOD_VALIDATION_ROOT="${OOD_VALIDATION_ROOT:-${OOD_PACKAGE_ROOT}/validation/candidate_roots/q1_pplx_gate_dev}"
OOD_TEST_ROOT="${OOD_TEST_ROOT:-${OOD_PACKAGE_ROOT}/test/candidate_roots/q1_pplx_gate_dev}"

CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
THRESHOLDS="${THRESHOLDS:-}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/rankstage_l2_atom_hidden_gate_eval_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/rankstage_l2_atom_hidden_gate_eval_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${GATE_CHECKPOINT}" \
  "${OOD_VALIDATION_ROOT}/candidate_rows.jsonl" \
  "${OOD_TEST_ROOT}/candidate_rows.jsonl" \
  "${REPO_ROOT}/scripts/eval_rankstage_l2_atom_hidden_gate.py" \
  "${REPO_ROOT}/scripts/train_rankstage_l2_atom_hidden_gate.py" \
  "${REPO_ROOT}/scripts/analyze_rankstage_l2_atom_runtime_gate.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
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
echo "==== RankStage-L2 S45 S44b hidden gate Q1 closure eval start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "gate_checkpoint=${GATE_CHECKPOINT}"
echo "ood_validation_root=${OOD_VALIDATION_ROOT}"
echo "ood_test_root=${OOD_TEST_ROOT}"
echo "thresholds=${THRESHOLDS:-checkpoint_default}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

container="${SESSION_NAME}"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true

threshold_args=()
for threshold in ${THRESHOLDS}; do
  threshold_args+=(--gate-threshold "\${threshold}")
done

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
  python3 scripts/eval_rankstage_l2_atom_hidden_gate.py \\
    --gate-checkpoint "${GATE_CHECKPOINT}" \\
    --candidate-root "${OOD_VALIDATION_ROOT}" \\
    --candidate-root "${OOD_TEST_ROOT}" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --scale 0.00 \\
    --scale 0.50 \\
    --scale 0.75 \\
    --scale 1.00 \\
    "\${threshold_args[@]}" \\
    --device cuda

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 S45 S44b hidden gate Q1 closure eval done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
