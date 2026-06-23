#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B1 clean CE short smoke on GPU0.
#
# Runs A1-best -> H160 clean CE for B-low and/or B-m310 profile. The default
# RUN_ID=both queues both profiles sequentially in one detached tmux session.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

H160_ROOT="${H160_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean}"
TRAIN_ROOT="${TRAIN_ROOT:-${H160_ROOT}/q1_train_pplx_candidate_root_h160_clean}"
EVAL_ROOT="${EVAL_ROOT:-${H160_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"
A1_CHECKPOINT="${A1_CHECKPOINT:-${RUNS_ROOT}/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt}"

RUN_ID="${RUN_ID:-both}" # both, b1-low, b1-m310
RUN_SUFFIX="${RUN_SUFFIX:-v1}"
TRAIN_STEPS="${TRAIN_STEPS:-2000}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-40}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500,750,1000,1500,2000}"
TRAIN_ST_AFTER="${TRAIN_ST_AFTER:-1}"
LR="${LR:-5.0e-6}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
CANDIDATE_K="${CANDIDATE_K:-160}"
N_FEATURES="${N_FEATURES:-16384}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-64}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
SEED="${SEED:-42013}"
TORCH_COMPILE="${TORCH_COMPILE:-off}"
TORCH_COMPILE_MODE="${TORCH_COMPILE_MODE:-reduce-overhead}"
FORCE="${FORCE:-0}"

QUEUE_NAME="q2-stageb-b1-clean-ce-q64d96-b${TRAIN_STEPS}-${RUN_SUFFIX}"
SESSION_NAME="${SESSION_NAME:-${QUEUE_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

case "${RUN_ID}" in
  both|b1-low|b1-m310) ;;
  *)
    echo "unsupported RUN_ID=${RUN_ID}; use both, b1-low, or b1-m310" >&2
    exit 2
    ;;
esac

for path in \
  "${A1_CHECKPOINT}" \
  "${TRAIN_ROOT}/candidate_rows.jsonl" \
  "${TRAIN_ROOT}/documents.jsonl" \
  "${TRAIN_ROOT}/queries.jsonl" \
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${EVAL_ROOT}/documents.jsonl" \
  "${EVAL_ROOT}/queries.jsonl" \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \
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

echo "==== Q2 Stage-B B1 clean CE start \$(date -Is) ===="
echo "run_id=${RUN_ID}"
echo "queue_name=${QUEUE_NAME}"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "a1_checkpoint=${A1_CHECKPOINT}"
echo "steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "torch_compile=${TORCH_COMPILE} mode=${TORCH_COMPILE_MODE}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

run_profile() {
  local profile="\$1"
  local sparse_weight="\$2"
  local bm25_weight="\$3"
  local run_name="ii42-q2-stageb-\${profile}-a1-h160-clean-ce-q64d96-b${TRAIN_STEPS}-${RUN_SUFFIX}"
  local output_dir="${RUNS_ROOT}/\${run_name}"
  local summary_path="\${output_dir}/bm25sae_stageb_summary.json"
  local container="${SESSION_NAME}_\${profile}"
  container="\${container//[^A-Za-z0-9_]/_}"

  echo "== \$(date -Is) profile=\${profile} sparse_weight=\${sparse_weight} bm25_weight=\${bm25_weight} =="
  echo "run_name=\${run_name}"
  echo "output_dir=\${output_dir}"
  if [[ "${FORCE}" != "1" && -s "\${summary_path}" ]]; then
    echo "skip completed profile=\${profile}: \${summary_path}"
    return
  fi

  mkdir -p "\${output_dir}"
  docker rm -f "\${container}" >/dev/null 2>&1 || true
  local docker_cmd=(
    docker run --rm
    --name "\${container}"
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
      --init-checkpoint "${A1_CHECKPOINT}"
      --run-name "\${run_name}"
      --checkpoint-id "\${run_name}"
      --output-dir "\${output_dir}"
      --candidate-k "${CANDIDATE_K}"
      --n-features "${N_FEATURES}"
      --feature-k "${DOC_FEATURE_K}"
      --query-feature-k "${QUERY_FEATURE_K}"
      --doc-feature-k "${DOC_FEATURE_K}"
      --active-k-schedule none
      --steps "${TRAIN_STEPS}"
      --st-after "${TRAIN_ST_AFTER}"
      --batch-size "${TRAIN_BATCH_SIZE}"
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
      --initial-bm25-scale "\${bm25_weight}"
      --fusion-bm25-mode additive
      --sae-score-mode m310_latent_plus_sparse_dot
      --m310-latent-score-weight 1.0
      --m310-sparse-dot-weight "\${sparse_weight}"
      --latent-bm25-tf-transform binary
      --latent-bm25-query-transform raw
      --latent-bm25-length-mode l0
      --latent-bm25-k1 1.2
      --latent-bm25-b 0.0
      --latent-bm25-idf-source ema
      --latent-bm25-idf-ema-decay 0.95
      --latent-bm25-idf-snapshot-every "${TRAIN_EVAL_EVERY}"
      --loss-recall 0.0
      --loss-single-ce 0.0
      --loss-multi-ce 1.0
      --loss-teacher-kl 0.0
      --loss-teacher-rank-pairwise 0.0
      --loss-teacher-positive-ce 0.0
      --loss-row-pairwise-preference 0.0
      --loss-old-only-pairwise 0.0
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
      --eval-every "${TRAIN_EVAL_EVERY}"
      --save-checkpoint-steps "${TRAIN_SAVE_STEPS}"
      --no-initial-eval
      --seed "${SEED}"
      --indexed-doc-bank
      --checkpoint-prefix bm25sae_stageb
      --summary-filename bm25sae_stageb_summary.json
      --checkpoint-stage stage_b_clean_ce_q2
      --lineage "Q2 Stage-B B1 clean CE from A1-anneal best, profile=\${profile}"
      --experiment-stage Q2-StageB-B1
      --stage-b-rows-label "q2-stageb-b1:h160-clean:a1-init:\${profile}"
  )

  printf 'docker_command='
  printf '%q ' "\${docker_cmd[@]}"
  printf '\\n'
  "\${docker_cmd[@]}"
  echo "== \$(date -Is) done profile=\${profile} =="
}

case "${RUN_ID}" in
  both)
    run_profile b1-low 0.5 0.46
    run_profile b1-m310 1.0 0.75
    ;;
  b1-low)
    run_profile b1-low 0.5 0.46
    ;;
  b1-m310)
    run_profile b1-m310 1.0 0.75
    ;;
esac

python3 - <<'PY'
import json
from pathlib import Path

runs_root = Path("${RUNS_ROOT}")
steps = "${TRAIN_STEPS}"
suffix = "${RUN_SUFFIX}"
profiles = ["b1-low", "b1-m310"] if "${RUN_ID}" == "both" else ["${RUN_ID}"]
rows = []
for profile in profiles:
    run_name = f"ii42-q2-stageb-{profile}-a1-h160-clean-ce-q64d96-b{steps}-{suffix}"
    summary_path = runs_root / run_name / "bm25sae_stageb_summary.json"
    if not summary_path.exists():
        rows.append({
            "profile": profile,
            "run_name": run_name,
            "status": "missing",
            "summary": str(summary_path),
        })
        continue
    payload = json.loads(summary_path.read_text())
    best = payload.get("best_event") or {}
    final = payload.get("final_event") or {}
    rows.append({
        "profile": profile,
        "run_name": run_name,
        "status": "ok",
        "summary": str(summary_path),
        "best_step": best.get("step"),
        "best_selection_metric": best.get("selection_metric"),
        "best_bm25_sae_mrr20": (
            (best.get("bm25_sae_model") or {}).get("mrr@20")
        ),
        "best_bm25_sae_hit20": (
            (best.get("bm25_sae_model") or {}).get("hit@20")
        ),
        "final_step": final.get("step"),
        "final_selection_metric": final.get("selection_metric"),
        "elapsed_seconds": payload.get("elapsed_seconds"),
    })

summary = {"rows": rows}
out = runs_root / "${QUEUE_NAME}-summary.json"
out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\\n")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "==== Q2 Stage-B B1 clean CE done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "run_id=${RUN_ID}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "summary=${RUNS_ROOT}/${QUEUE_NAME}-summary.json"
