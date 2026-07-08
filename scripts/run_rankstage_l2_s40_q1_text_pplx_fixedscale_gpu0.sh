#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s40-q1-text-pplx-fixedscale_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s40_q1_text_pplx_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

S31_CHECKPOINT="${S31_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
OOD_PACKAGE_ROOT="${OOD_PACKAGE_ROOT:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z}"

CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/summary/rankstage_l2_ood_closure_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/summary/rankstage_l2_ood_closure_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

ROOTS=(
  "${OOD_PACKAGE_ROOT}/validation/candidate_roots/q1_pplx_gate_dev"
  "${OOD_PACKAGE_ROOT}/test/candidate_roots/q1_pplx_gate_dev"
  "${OOD_PACKAGE_ROOT}/validation/candidate_roots/q1_text_gate_dev"
  "${OOD_PACKAGE_ROOT}/test/candidate_roots/q1_text_gate_dev"
)

for path in \
  "${S31_CHECKPOINT}" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/analyze_rankstage_l2_atom_transformer_ood_failures.py" \
  "${REPO_ROOT}/scripts/summarize_rankstage_l2_ood_closure.py" \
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
echo "==== RankStage-L2 S40 q1 text+pplx fixed-scale OOD start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "checkpoint=${S31_CHECKPOINT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "ood_package=${OOD_PACKAGE_ROOT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

run_audit() {
  local label="\$1"
  local scalar_ablation="\$2"
  local delta_scale="\$3"
  local out_dir="${OUTPUT_ROOT}/\${label}"
  local container="${SESSION_NAME}_\${label}"
  container="\${container//[^A-Za-z0-9_]/_}"
  docker rm -f "\${container}" >/dev/null 2>&1 || true
  echo "[audit] \$(date -Is) label=\${label} scalar=\${scalar_ablation} delta_scale=\${delta_scale}"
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
    python3 scripts/analyze_rankstage_l2_atom_transformer_ood_failures.py \\
      --head-checkpoint "${S31_CHECKPOINT}" \\
      --init-checkpoint "${INIT_CHECKPOINT}" \\
      --candidate-root "${OOD_PACKAGE_ROOT}/validation/candidate_roots/q1_pplx_gate_dev" \\
      --candidate-root "${OOD_PACKAGE_ROOT}/test/candidate_roots/q1_pplx_gate_dev" \\
      --candidate-root "${OOD_PACKAGE_ROOT}/validation/candidate_roots/q1_text_gate_dev" \\
      --candidate-root "${OOD_PACKAGE_ROOT}/test/candidate_roots/q1_text_gate_dev" \\
      --output-dir "\${out_dir}" \\
      --run-name "${RUN_NAME}_\${label}" \\
      --candidate-k "${CANDIDATE_K}" \\
      --eval-batch-size "${EVAL_BATCH_SIZE}" \\
      --top-n 100 \\
      --scalar-ablation "\${scalar_ablation}" \\
      --delta-scale-override "\${delta_scale}" \\
      --device cuda
}

run_audit s31_none_scale1p00 none 1.00
run_audit s31_zero_bm25_scale0p00 bm25 0.00
run_audit s31_zero_bm25_scale0p50 bm25 0.50
run_audit s31_zero_bm25_scale0p75 bm25 0.75
run_audit s31_zero_bm25_scale1p00 bm25 1.00

echo "[summary] \$(date -Is)"
python3 "${REPO_ROOT}/scripts/summarize_rankstage_l2_ood_closure.py" \\
  --input "s31_none_scale1p00=${OUTPUT_ROOT}/s31_none_scale1p00/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \\
  --input "s31_zero_bm25_scale0p00=${OUTPUT_ROOT}/s31_zero_bm25_scale0p00/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \\
  --input "s31_zero_bm25_scale0p50=${OUTPUT_ROOT}/s31_zero_bm25_scale0p50/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \\
  --input "s31_zero_bm25_scale0p75=${OUTPUT_ROOT}/s31_zero_bm25_scale0p75/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \\
  --input "s31_zero_bm25_scale1p00=${OUTPUT_ROOT}/s31_zero_bm25_scale1p00/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \\
  --output-dir "${OUTPUT_ROOT}/summary" \\
  --run-name "${RUN_NAME}_summary" \\
  --major-family-min-rows 20

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 S40 q1 text+pplx fixed-scale OOD done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
