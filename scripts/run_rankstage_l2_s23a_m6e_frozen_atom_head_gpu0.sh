#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s23a-m6e-frozen-atom-linear-head-local20_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s23a_m6e_frozen_atom_head_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s23-m6e-atom-head-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

SOURCE_RUN_ROOT="${SOURCE_RUN_ROOT:-${RUNS_ROOT}/rankstage-l2-s20-atom-v1/ii42-rankstage-l2-s20a-atom-local20-qwen4-b2recall020-smoke_20260707T002859Z}"
TRAIN_ROOT="${TRAIN_ROOT:-${SOURCE_RUN_ROOT}/candidate_roots/train_local20}"
EVAL_ROOT="${EVAL_ROOT:-${SOURCE_RUN_ROOT}/candidate_roots/validation_local20}"
TEST_ROOT="${TEST_ROOT:-${SOURCE_RUN_ROOT}/candidate_roots/test_local20}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

CANDIDATE_K="${CANDIDATE_K:-20}"
TRAIN_STEPS="${TRAIN_STEPS:-1000}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
EVAL_EVERY="${EVAL_EVERY:-100}"
LR="${LR:-2.0e-3}"
HEAD_HIDDEN="${HEAD_HIDDEN:-0}"
SEED="${SEED:-42310}"
SAVE_STEPS="${SAVE_STEPS:-500,1000}"
SELECTION_LABEL="${SELECTION_LABEL:-head_model}"
SELECTION_METRIC="${SELECTION_METRIC:-ndcg@20}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${TRAIN_ROOT}/candidate_rows.jsonl" \
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${TEST_ROOT}/candidate_rows.jsonl" \
  "${INIT_CHECKPOINT}"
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
echo "==== RankStage-L2 S23a M6E frozen atom head start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "source_run_root=${SOURCE_RUN_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "test_root=${TEST_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR} head_hidden=${HEAD_HIDDEN}"
echo "selection=${SELECTION_LABEL}.${SELECTION_METRIC}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

docker rm -f "${SESSION_NAME}_train" >/dev/null 2>&1 || true
docker run --rm \\
  --name "${SESSION_NAME}_train" \\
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
  python3 scripts/train_rankstage_l2_frozen_atom_head.py \\
    --train-root "${TRAIN_ROOT}" \\
    --eval-root "${EVAL_ROOT}" \\
    --test-root "${TEST_ROOT}" \\
    --init-checkpoint "${INIT_CHECKPOINT}" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --steps "${TRAIN_STEPS}" \\
    --batch-size "${TRAIN_BATCH_SIZE}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --lr "${LR}" \\
    --head-hidden "${HEAD_HIDDEN}" \\
    --selection-label "${SELECTION_LABEL}" \\
    --selection-metric "${SELECTION_METRIC}" \\
    --eval-every "${EVAL_EVERY}" \\
    --save-checkpoint-steps "${SAVE_STEPS}" \\
    --seed "${SEED}" \\
    --device cuda

echo "==== RankStage-L2 S23a M6E frozen atom head done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
