#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-A speed test launcher. Runs short bf16 + torch.compile trials on GPU0.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

H160_ROOT="${H160_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean}"
TRAIN_ROOT="${TRAIN_ROOT:-${H160_ROOT}/q1_train_pplx_candidate_root_h160_clean}"
EVAL_ROOT="${EVAL_ROOT:-${H160_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"

RUN_ID="${RUN_ID:-a0-direct}"
BENCH_RUN_NAME="${BENCH_RUN_NAME:-ii42-q2-stagea-simplea13-lt-${RUN_ID}-bench-v1}"
SESSION_NAME="${SESSION_NAME:-${BENCH_RUN_NAME//-/_}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/${BENCH_RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

BENCH_BATCHES="${BENCH_BATCHES:-8 12 16 20 24}"
BENCH_STEPS="${BENCH_STEPS:-30}"
BENCH_EVAL_EVERY="${BENCH_EVAL_EVERY:-30}"
BENCH_MAX_TRAIN_ROWS="${BENCH_MAX_TRAIN_ROWS:-2048}"
BENCH_MAX_EVAL_ROWS="${BENCH_MAX_EVAL_ROWS:-512}"
CANDIDATE_K="${CANDIDATE_K:-160}"
N_FEATURES="${N_FEATURES:-16384}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-64}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
LR="${LR:-5.0e-6}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
SEED="${SEED:-42013}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"
TORCH_COMPILE="${TORCH_COMPILE:-on}"
TORCH_COMPILE_MODE="${TORCH_COMPILE_MODE:-reduce-overhead}"

ACTIVE_K_SCHEDULE="none"
SCHEDULE_QUERY_START="${SCHEDULE_QUERY_START:-96}"
SCHEDULE_DOC_START="${SCHEDULE_DOC_START:-192}"
SCHEDULE_QUERY_END="${SCHEDULE_QUERY_END:-64}"
SCHEDULE_DOC_END="${SCHEDULE_DOC_END:-96}"
LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-}"
OLD_ONLY_AUX_ROOT="${OLD_ONLY_AUX_ROOT:-}"
OLD_ONLY_AUX_CANDIDATE_K="${OLD_ONLY_AUX_CANDIDATE_K:-100}"
OLD_ONLY_AUX_BATCH_SIZE="${OLD_ONLY_AUX_BATCH_SIZE:-}"
OLD_ONLY_AUX_MAX_ROWS="${OLD_ONLY_AUX_MAX_ROWS:-0}"
OLD_ONLY_AUX_EVERY="${OLD_ONLY_AUX_EVERY:-1}"

case "${RUN_ID}" in
  a0-direct)
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.0}"
    ;;
  a1-anneal)
    ACTIVE_K_SCHEDULE="linear"
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.0}"
    ;;
  a2-a13lite)
    ACTIVE_K_SCHEDULE="linear"
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.01}"
    OLD_ONLY_AUX_ROOT="${OLD_ONLY_AUX_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1}"
    OLD_ONLY_AUX_BATCH_SIZE="${OLD_ONLY_AUX_BATCH_SIZE:-4}"
    ;;
  a2-pi-tail)
    ACTIVE_K_SCHEDULE="none"
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.0}"
    OLD_ONLY_AUX_BATCH_SIZE="${OLD_ONLY_AUX_BATCH_SIZE:-0}"
    ;;
  *)
    echo "unsupported RUN_ID=${RUN_ID}; use a0-direct, a1-anneal, a2-a13lite, or a2-pi-tail" >&2
    exit 2
    ;;
esac

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q2 Stage-A SimpleA13-LT bench start \$(date -Is) ===="
echo "run_id=${RUN_ID}"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "log_path=${LOG_PATH}"
echo "bench_batches=${BENCH_BATCHES}"
echo "bench_steps=${BENCH_STEPS}"
echo "torch_compile=${TORCH_COMPILE} mode=${TORCH_COMPILE_MODE}"
echo "old_only_aux_root=${OLD_ONLY_AUX_ROOT}"
echo "old_only_aux_candidate_k=${OLD_ONLY_AUX_CANDIDATE_K}"
echo "old_only_aux_batch_size=${OLD_ONLY_AUX_BATCH_SIZE}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

for path in \\
  "${TRAIN_ROOT}/candidate_rows.jsonl" \\
  "${TRAIN_ROOT}/documents.jsonl" \\
  "${TRAIN_ROOT}/queries.jsonl" \\
  "${EVAL_ROOT}/candidate_rows.jsonl" \\
  "${EVAL_ROOT}/documents.jsonl" \\
  "${EVAL_ROOT}/queries.jsonl" \\
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \\
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "\${path}" ]]; then
    echo "missing input: \${path}" >&2
    exit 1
  fi
done

echo "---- host GPU state before bench ----"
nvidia-smi -L
nvidia-smi

EXTRA_ARGS=()
if [[ "${INDEXED_DOC_BANK}" == "1" ]]; then
  EXTRA_ARGS+=(--indexed-doc-bank)
fi
if [[ -n "${OLD_ONLY_AUX_ROOT}" && "${OLD_ONLY_AUX_BATCH_SIZE}" != "0" ]]; then
  for path in \\
    "${OLD_ONLY_AUX_ROOT}/candidate_rows.jsonl" \\
    "${OLD_ONLY_AUX_ROOT}/documents.jsonl" \\
    "${OLD_ONLY_AUX_ROOT}/queries.jsonl"
  do
    if [[ ! -s "\${path}" ]]; then
      echo "missing old-only aux input: \${path}" >&2
      exit 1
    fi
  done
  EXTRA_ARGS+=(
    --old-only-aux-root "${OLD_ONLY_AUX_ROOT}"
    --old-only-aux-candidate-k "${OLD_ONLY_AUX_CANDIDATE_K}"
    --old-only-aux-batch-size "${OLD_ONLY_AUX_BATCH_SIZE}"
    --old-only-aux-max-rows "${OLD_ONLY_AUX_MAX_ROWS}"
    --old-only-aux-every "${OLD_ONLY_AUX_EVERY}"
  )
fi

run_one() {
  local batch="\$1"
  local run_name="${BENCH_RUN_NAME}-b\${batch}"
  local output_dir="${OUTPUT_ROOT}/b\${batch}"
  mkdir -p "\${output_dir}"
  echo "---- bench batch=\${batch} start \$(date -Is) ----"

  local docker_cmd=(
    docker run --rm
    --gpus "device=0"
    --shm-size 8g
    --ipc=host
    --ulimit memlock=-1
    --ulimit stack=67108864
    -e CUDA_VISIBLE_DEVICES=0
    -e NVIDIA_VISIBLE_DEVICES=0
    -e PYTHONUNBUFFERED=1
    -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src"
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
    -v "${REPO_ROOT}:${REPO_ROOT}"
    -w "${REPO_ROOT}"
    "${IMAGE}"
    python3 scripts/research_sae_m130_bm25sae_stage_b_train.py
      --train-root "${TRAIN_ROOT}"
      --eval-root "${EVAL_ROOT}"
      --run-name "\${run_name}"
      --checkpoint-id "\${run_name}"
      --output-dir "\${output_dir}"
      --candidate-k "${CANDIDATE_K}"
      --n-features "${N_FEATURES}"
      --feature-k "${DOC_FEATURE_K}"
      --query-feature-k "${QUERY_FEATURE_K}"
      --doc-feature-k "${DOC_FEATURE_K}"
      --active-k-schedule "${ACTIVE_K_SCHEDULE}"
      --schedule-query-feature-k-start "${SCHEDULE_QUERY_START}"
      --schedule-doc-feature-k-start "${SCHEDULE_DOC_START}"
      --schedule-query-feature-k-end "${SCHEDULE_QUERY_END}"
      --schedule-doc-feature-k-end "${SCHEDULE_DOC_END}"
      --active-k-warmup-frac 0.10
      --active-k-anneal-end-frac 0.70
      --steps "${BENCH_STEPS}"
      --st-after 1
      --batch-size "\${batch}"
      --eval-batch-size "${EVAL_BATCH_SIZE}"
      --lr "${LR}"
      --device cuda
      --amp-dtype bf16
      --matmul-precision high
      --optimizer-fused auto
      --torch-compile "${TORCH_COMPILE}"
      --torch-compile-mode "${TORCH_COMPILE_MODE}"
      --freeze-fusion-scales
      --initial-sae-scale 1.0
      --initial-bm25-scale 0.0
      --sae-score-mode m310_latent_plus_sparse_dot
      --m310-latent-score-weight 1.0
      --m310-sparse-dot-weight 0.5
      --latent-bm25-tf-transform binary
      --latent-bm25-query-transform raw
      --latent-bm25-length-mode l0
      --latent-bm25-k1 1.2
      --latent-bm25-b 0.0
      --latent-bm25-idf-source ema
      --latent-bm25-idf-ema-decay 0.95
      --latent-bm25-idf-snapshot-every "${BENCH_EVAL_EVERY}"
      --loss-recall 0.0
      --loss-single-ce 0.0
      --loss-multi-ce 1.0
      --loss-teacher-kl 0.0
      --loss-teacher-rank-pairwise 0.0
      --loss-teacher-positive-ce 0.0
      --loss-row-pairwise-preference 0.0
      --loss-old-only-pairwise "${LOSS_OLD_ONLY_PAIRWISE}"
      --old-only-pairwise-margin 0.05
      --old-only-pairwise-multiplier 8.0
      --loss-complement 0.0
      --loss-final-hard-pairwise 0.0
      --loss-sae-hard-pairwise 0.0
      --loss-final-graded-pairwise 0.0
      --loss-sae-graded-pairwise 0.0
      --loss-final-bm25-noharm 0.0
      --loss-sae-bm25-noharm 0.0
      --loss-reconstruction 0.0
      --loss-k-budget 0.0
      --loss-scale-regularization 0.0
      --selection-hit-k 20
      --selection-hit-weight 1.0
      --selection-mrr-weight 1.0
      --selection-scale-drift-weight 0.0
      --eval-every "${BENCH_EVAL_EVERY}"
      --max-train-rows "${BENCH_MAX_TRAIN_ROWS}"
      --max-eval-rows "${BENCH_MAX_EVAL_ROWS}"
      --no-initial-eval
      --seed "${SEED}"
      --checkpoint-prefix bm25sae_stagea
      --summary-filename bm25sae_stagea_summary.json
      --checkpoint-stage stage_a_retrieval_native_candidate_ce
      --lineage "Q2-StageA-SimpleA13-LT ${RUN_ID} bf16 compile speed bench"
      --experiment-stage Q2-StageA-Bench
      --stage-b-rows-label q2-stagea-simplea13-lt:q1-h160-clean:bench
      "\${EXTRA_ARGS[@]}"
  )
  printf 'docker_command='
  printf '%q ' "\${docker_cmd[@]}"
  printf '\\n'
  "\${docker_cmd[@]}"
  echo "---- bench batch=\${batch} done \$(date -Is) ----"
}

for batch in ${BENCH_BATCHES}; do
  run_one "\${batch}"
done

python3 - "${OUTPUT_ROOT}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
rows = []
for path in sorted(root.glob("b*/bm25sae_stagea_summary.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    best = payload.get("best_event") or {}
    batch = int(path.parent.name.removeprefix("b"))
    elapsed = float(payload.get("elapsed_seconds") or 0.0)
    steps = int(best.get("step") or 0)
    rows.append({
        "batch_size": batch,
        "elapsed_seconds": elapsed,
        "seconds_per_step": elapsed / max(1, steps),
        "step": steps,
        "selection_metric": best.get("selection_metric"),
        "loss": best.get("loss"),
    })
print(json.dumps(rows, indent=2, sort_keys=True))
(root / "bench_summary.json").write_text(
    json.dumps(rows, indent=2, sort_keys=True) + "\\n",
    encoding="utf-8",
)
PY

echo "==== Q2 Stage-A SimpleA13-LT bench done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "run_id=${RUN_ID}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output=${OUTPUT_ROOT}"
