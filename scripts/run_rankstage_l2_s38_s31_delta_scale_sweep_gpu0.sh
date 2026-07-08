#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s38-s31-zerobm25-deltascale_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s38_s31_deltascale_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

S31_CHECKPOINT="${S31_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
OOD_PACKAGE_ROOT="${OOD_PACKAGE_ROOT:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z}"
OOD_VALIDATION_ROOT="${OOD_VALIDATION_ROOT:-${OOD_PACKAGE_ROOT}/validation/candidate_roots/q1_pplx_gate_dev}"
OOD_TEST_ROOT="${OOD_TEST_ROOT:-${OOD_PACKAGE_ROOT}/test/candidate_roots/q1_pplx_gate_dev}"
S31_BASELINE_JSONL="${S31_BASELINE_JSONL:-${RUNS_ROOT}/rankstage-l2-s33-ood-instability-analysis-v1/s31_mixed7_balanced/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl}"

CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
SCALES="${SCALES:-0.00 0.05 0.10 0.20 0.30 0.50 0.75 1.00}"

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

for path in \
  "${S31_CHECKPOINT}" \
  "${INIT_CHECKPOINT}" \
  "${OOD_VALIDATION_ROOT}/candidate_rows.jsonl" \
  "${OOD_TEST_ROOT}/candidate_rows.jsonl" \
  "${S31_BASELINE_JSONL}" \
  "${REPO_ROOT}/scripts/analyze_rankstage_l2_atom_transformer_ood_failures.py" \
  "${REPO_ROOT}/scripts/summarize_rankstage_l2_ood_closure.py" \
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
echo "==== RankStage-L2 S38 S31 zero-BM25 delta-scale sweep start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "checkpoint=${S31_CHECKPOINT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "scales=${SCALES}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

for scale in ${SCALES}; do
  safe_scale="\${scale//./p}"
  label="s31_zero_bm25_scale\${safe_scale}"
  out_dir="${OUTPUT_ROOT}/\${label}"
  container="${SESSION_NAME}_\${label}"
  container="\${container//[^A-Za-z0-9_]/_}"
  docker rm -f "\${container}" >/dev/null 2>&1 || true
  echo "[audit] \$(date -Is) label=\${label} delta_scale=\${scale}"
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
      --candidate-root "${OOD_VALIDATION_ROOT}" \\
      --candidate-root "${OOD_TEST_ROOT}" \\
      --output-dir "\${out_dir}" \\
      --run-name "${RUN_NAME}_\${label}" \\
      --candidate-k "${CANDIDATE_K}" \\
      --eval-batch-size "${EVAL_BATCH_SIZE}" \\
      --top-n 100 \\
      --scalar-ablation bm25 \\
      --delta-scale-override "\${scale}" \\
      --device cuda
done

summary_args=(--input "s31_baseline=${S31_BASELINE_JSONL}")
for scale in ${SCALES}; do
  safe_scale="\${scale//./p}"
  label="s31_zero_bm25_scale\${safe_scale}"
  summary_args+=(--input "\${label}=${OUTPUT_ROOT}/\${label}/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl")
done

echo "[summary] \$(date -Is)"
python3 "${REPO_ROOT}/scripts/summarize_rankstage_l2_ood_closure.py" \\
  "\${summary_args[@]}" \\
  --output-dir "${OUTPUT_ROOT}/summary" \\
  --run-name "${RUN_NAME}_summary" \\
  --major-family-min-rows 20

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 S38 S31 zero-BM25 delta-scale sweep done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
