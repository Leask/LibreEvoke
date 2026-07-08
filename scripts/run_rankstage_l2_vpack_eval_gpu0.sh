#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
GPU_DEVICE="${GPU_DEVICE:-0}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-vpack-eval_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_vpack_eval_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

S31_HEAD="${S31_HEAD:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
VPACK_ROOT="${VPACK_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-vpack-v0-v6_20260708T1650Z/candidate_roots}"

CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
MAX_ROWS="${MAX_ROWS:-0}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-200}"
BASELINE_LABEL="${BASELINE_LABEL:-m6e_atom}"
SCALAR_ABLATION="${SCALAR_ABLATION:-bm25}"
SEED="${SEED:-42920}"

ROOTS=(
  "${VPACK_ROOT}/V0_id_imitation_holdout"
  "${VPACK_ROOT}/V1_source_balanced_synthetic_holdout"
  "${VPACK_ROOT}/V2_positive_position_stratified"
  "${VPACK_ROOT}/V3_base_teacher_agree_noop"
  "${VPACK_ROOT}/V4_teacher_base_conflict"
  "${VPACK_ROOT}/V5_domain_transfer_qrel"
  "${VPACK_ROOT}/V6_strict_ood_qrel"
)

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/rankstage_l2_atom_transformer_ood_eval_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/rankstage_l2_atom_transformer_ood_eval_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${S31_HEAD}" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/eval_rankstage_l2_atom_transformer_reranker.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

for root in "${ROOTS[@]}"; do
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

mkdir -p "${OUTPUT_ROOT}"
echo "==== RankStage-L2 VPack eval start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "head=${S31_HEAD}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "vpack_root=${VPACK_ROOT}"
echo "scalar_ablation=${SCALAR_ABLATION}"
echo "candidate_k=${CANDIDATE_K} eval_batch_size=${EVAL_BATCH_SIZE} max_rows=${MAX_ROWS}"
echo "baseline_label=${BASELINE_LABEL}"
echo "gpu_policy=GPU${GPU_DEVICE} via docker --gpus device=${GPU_DEVICE} and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

container="${SESSION_NAME}"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true

docker run --rm \\
  --name "\${container}" \\
  --gpus "device=${GPU_DEVICE}" \\
  --shm-size 8g \\
  --ipc=host \\
  --ulimit memlock=-1 \\
  --ulimit stack=67108864 \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=${GPU_DEVICE} \\
  -e PYTHONUNBUFFERED=1 \\
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -w "${REPO_ROOT}" \\
  "${IMAGE}" \\
  python3 scripts/eval_rankstage_l2_atom_transformer_reranker.py \\
    --head-checkpoint "${S31_HEAD}" \\
    --init-checkpoint "${INIT_CHECKPOINT}" \\
    --candidate-root "${VPACK_ROOT}/V0_id_imitation_holdout" \\
    --candidate-root "${VPACK_ROOT}/V1_source_balanced_synthetic_holdout" \\
    --candidate-root "${VPACK_ROOT}/V2_positive_position_stratified" \\
    --candidate-root "${VPACK_ROOT}/V3_base_teacher_agree_noop" \\
    --candidate-root "${VPACK_ROOT}/V4_teacher_base_conflict" \\
    --candidate-root "${VPACK_ROOT}/V5_domain_transfer_qrel" \\
    --candidate-root "${VPACK_ROOT}/V6_strict_ood_qrel" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --max-rows "${MAX_ROWS}" \\
    --baseline-label "${BASELINE_LABEL}" \\
    --scalar-ablation "${SCALAR_ABLATION}" \\
    --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \\
    --seed "${SEED}" \\
    --device cuda

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 VPack eval done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
