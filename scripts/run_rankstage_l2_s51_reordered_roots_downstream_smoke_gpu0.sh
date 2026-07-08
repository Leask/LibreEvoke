#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s51-reordered-roots-downstream-smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s51_reordered_smoke_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

S50_ROOT="${S50_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s50-reordered-broad_20260708T121145Z/candidate_roots}"
S31_CHECKPOINT="${S31_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

CANDIDATE_K="${CANDIDATE_K:-20}"
LOADER_MAX_ROWS="${LOADER_MAX_ROWS:-128}"
EVAL_MAX_ROWS="${EVAL_MAX_ROWS:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
BOOTSTRAP_SAMPLES="${BOOTSTRAP_SAMPLES:-0}"
SEED="${SEED:-43150}"

ROOTS=(
  "${S50_ROOT}/heldout_q1_heldout_pplx_candidate_root_h160_clean"
  "${S50_ROOT}/holdout"
  "${S50_ROOT}/p12_test_all_local20"
  "${S50_ROOT}/p12_validation_all_local20"
  "${S50_ROOT}/q1_ood_test_all_local20"
  "${S50_ROOT}/q1_ood_validation_all_local20"
  "${S50_ROOT}/test_local20"
  "${S50_ROOT}/validation_local20"
)

LABELS=(
  "heldout_q1"
  "q1_specialist_holdout"
  "p12_test"
  "p12_validation"
  "q1_ood_test"
  "q1_ood_validation"
  "s20_test"
  "s20_validation"
)

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/evaluator_smoke/rankstage_l2_atom_transformer_ood_eval_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/evaluator_smoke/rankstage_l2_atom_transformer_ood_eval_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${S31_CHECKPOINT}" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/smoke_rankstage_l2_reordered_candidate_roots.py" \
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
    if [[ ! -e "${root}/${name}" ]]; then
      echo "missing input: ${root}/${name}" >&2
      exit 1
    fi
  done
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

mkdir -p "${OUTPUT_ROOT}/loader_smoke" "${OUTPUT_ROOT}/evaluator_smoke"
echo "==== RankStage-L2 S51 reordered roots downstream smoke start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "s50_root=${S50_ROOT}"
echo "s31_checkpoint=${S31_CHECKPOINT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "loader_max_rows=${LOADER_MAX_ROWS}"
echo "eval_max_rows=${EVAL_MAX_ROWS}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

container="${SESSION_NAME}"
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
  bash -lc '
    set -Eeuo pipefail
    python3 scripts/smoke_rankstage_l2_reordered_candidate_roots.py \\
      --candidate-root "${ROOTS[0]}" --candidate-label "${LABELS[0]}" \\
      --candidate-root "${ROOTS[1]}" --candidate-label "${LABELS[1]}" \\
      --candidate-root "${ROOTS[2]}" --candidate-label "${LABELS[2]}" \\
      --candidate-root "${ROOTS[3]}" --candidate-label "${LABELS[3]}" \\
      --candidate-root "${ROOTS[4]}" --candidate-label "${LABELS[4]}" \\
      --candidate-root "${ROOTS[5]}" --candidate-label "${LABELS[5]}" \\
      --candidate-root "${ROOTS[6]}" --candidate-label "${LABELS[6]}" \\
      --candidate-root "${ROOTS[7]}" --candidate-label "${LABELS[7]}" \\
      --output-dir "${OUTPUT_ROOT}/loader_smoke" \\
      --run-name "${RUN_NAME}_loader_smoke" \\
      --candidate-k "${CANDIDATE_K}" \\
      --max-rows "${LOADER_MAX_ROWS}" \\
      --seed "${SEED}"

    python3 scripts/eval_rankstage_l2_atom_transformer_reranker.py \\
      --head-checkpoint "${S31_CHECKPOINT}" \\
      --init-checkpoint "${INIT_CHECKPOINT}" \\
      --candidate-root "${ROOTS[0]}" \\
      --candidate-root "${ROOTS[1]}" \\
      --candidate-root "${ROOTS[2]}" \\
      --candidate-root "${ROOTS[3]}" \\
      --candidate-root "${ROOTS[4]}" \\
      --candidate-root "${ROOTS[5]}" \\
      --candidate-root "${ROOTS[6]}" \\
      --candidate-root "${ROOTS[7]}" \\
      --output-dir "${OUTPUT_ROOT}/evaluator_smoke" \\
      --run-name "${RUN_NAME}_evaluator_smoke" \\
      --candidate-k "${CANDIDATE_K}" \\
      --eval-batch-size "${EVAL_BATCH_SIZE}" \\
      --max-rows "${EVAL_MAX_ROWS}" \\
      --baseline-label original \\
      --scalar-ablation bm25 \\
      --delta-scale-override 0.75 \\
      --bootstrap-samples "${BOOTSTRAP_SAMPLES}" \\
      --seed "${SEED}" \\
      --device cuda
  '

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 S51 reordered roots downstream smoke done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
