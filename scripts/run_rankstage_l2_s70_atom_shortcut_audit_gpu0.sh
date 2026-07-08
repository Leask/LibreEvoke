#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
GPU_DEVICE="${GPU_DEVICE:-0}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s70-atom-shortcut-audit_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s70_atom_shortcut_audit_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

S31_HEAD="${S31_HEAD:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
S31_DATA="${S31_DATA:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/data/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/candidate_roots}"
S20_ROOT="${S20_ROOT:-${RUNS_ROOT}/rankstage-l2-s20-atom-v1/ii42-rankstage-l2-s20a-atom-local20-qwen4-b2recall020-smoke_20260707T002859Z/candidate_roots}"
S26_ROOT="${S26_ROOT:-${RUNS_ROOT}/rankstage-l2-s26-full-data-v1/ii42-rankstage-l2-s26a-clean-id-full-data-conservative_20260707T044042Z/candidate_roots}"
Q1_HELDOUT="${Q1_HELDOUT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_heldout_pplx_candidate_root_h160_clean}"
Q1_SPECIALIST="${Q1_SPECIALIST:-${RUNS_ROOT}/rankstage-l2-s25-ood-specialist-data-v1/q1_package_validation_split_20260707T_manual/holdout}"

CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
MAX_ROWS="${MAX_ROWS:-2500}"
SCALAR_ABLATION="${SCALAR_ABLATION:-bm25}"
TOP_ATOMS_PER_CHANNEL="${TOP_ATOMS_PER_CHANNEL:-16}"
TOP_ENRICHMENT_ROWS="${TOP_ENRICHMENT_ROWS:-5000}"
MIN_ATOM_COUNT="${MIN_ATOM_COUNT:-20}"
MIN_GROUP_COUNT="${MIN_GROUP_COUNT:-20}"
MIN_JOINT_COUNT="${MIN_JOINT_COUNT:-5}"
MASK_TOP_ATOMS="${MASK_TOP_ATOMS:-64}"
DISABLE_MASK_STRESS="${DISABLE_MASK_STRESS:-0}"

ROOTS=(
  "${S31_DATA}/mixed7_train_balanced"
  "${S31_DATA}/mixed7_holdout_balanced"
  "${Q1_HELDOUT}"
  "${Q1_SPECIALIST}"
  "${S20_ROOT}/validation_local20"
  "${S20_ROOT}/test_local20"
  "${S26_ROOT}/p12_validation_all_local20"
  "${S26_ROOT}/p12_test_all_local20"
  "${S26_ROOT}/q1_ood_validation_all_local20"
  "${S26_ROOT}/q1_ood_test_all_local20"
)

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/atom_shortcut_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/atom_shortcut_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${S31_HEAD}" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/analyze_rankstage_l2_atom_shortcuts.py" \
  "${REPO_ROOT}/scripts/analyze_rankstage_l2_rootcause_ood.py" \
  "${REPO_ROOT}/scripts/eval_rankstage_l2_atom_transformer_reranker.py" \
  "${REPO_ROOT}/scripts/eval_rankstage_l2_frozen_atom_head.py" \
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
echo "==== RankStage-L2 S70 atom shortcut audit start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "head=${S31_HEAD}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "max_rows_per_root=${MAX_ROWS}"
echo "scalar_ablation=${SCALAR_ABLATION}"
echo "top_atoms_per_channel=${TOP_ATOMS_PER_CHANNEL}"
echo "mask_top_atoms=${MASK_TOP_ATOMS}"
echo "disable_mask_stress=${DISABLE_MASK_STRESS}"
echo "gpu_policy=GPU${GPU_DEVICE} via docker --gpus device=${GPU_DEVICE} and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

extra_args=()
if [[ "${DISABLE_MASK_STRESS}" == "1" ]]; then
  extra_args+=(--disable-mask-stress)
fi

container="${SESSION_NAME}"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true

docker run --rm \\
  --name "\${container}" \\
  --gpus "device=${GPU_DEVICE}" \\
  --shm-size 8g \\
  --ipc=host \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=${GPU_DEVICE} \\
  -e PYTHONUNBUFFERED=1 \\
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -w "${REPO_ROOT}" \\
  "${IMAGE}" \\
  python3 scripts/analyze_rankstage_l2_atom_shortcuts.py \\
    --head-checkpoint "${S31_HEAD}" \\
    --init-checkpoint "${INIT_CHECKPOINT}" \\
    --candidate-root "${S31_DATA}/mixed7_train_balanced" \\
    --candidate-root "${S31_DATA}/mixed7_holdout_balanced" \\
    --candidate-root "${Q1_HELDOUT}" \\
    --candidate-root "${Q1_SPECIALIST}" \\
    --candidate-root "${S20_ROOT}/validation_local20" \\
    --candidate-root "${S20_ROOT}/test_local20" \\
    --candidate-root "${S26_ROOT}/p12_validation_all_local20" \\
    --candidate-root "${S26_ROOT}/p12_test_all_local20" \\
    --candidate-root "${S26_ROOT}/q1_ood_validation_all_local20" \\
    --candidate-root "${S26_ROOT}/q1_ood_test_all_local20" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --max-rows "${MAX_ROWS}" \\
    --scalar-ablation "${SCALAR_ABLATION}" \\
    --top-atoms-per-channel "${TOP_ATOMS_PER_CHANNEL}" \\
    --top-enrichment-rows "${TOP_ENRICHMENT_ROWS}" \\
    --min-atom-count "${MIN_ATOM_COUNT}" \\
    --min-group-count "${MIN_GROUP_COUNT}" \\
    --min-joint-count "${MIN_JOINT_COUNT}" \\
    --mask-top-atoms "${MASK_TOP_ATOMS}" \\
    "\${extra_args[@]}" \\
    --device cuda

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 S70 atom shortcut audit done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
