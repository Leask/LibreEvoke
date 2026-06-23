#!/usr/bin/env bash
set -Eeuo pipefail

# Q3.3 tri-seed short continuation on GPU0.
#
# Preconditions:
# - Q3.0 autopsy completed.
# - Q3.1 strict SAE-only primary loss path is available.
# - Q3.2 roots are physically separated; safe pair root is empty unless audited.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${REMOTE_ROOT}/q2_stagea_simplea13_lt_work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

Q3_ROOT_BASE="${Q3_ROOT_BASE:-${RUNS_ROOT}/ii42-q3-q2-sae-roots-v0}"
TRAIN_ROOT="${TRAIN_ROOT:-${Q3_ROOT_BASE}/q3_q2_sae_train_root_v0}"
EVAL_ROOT="${EVAL_ROOT:-${Q3_ROOT_BASE}/q3_q2_sae_dev_proxy_v0}"

RUN_NAME="${RUN_NAME:-ii42-q3-sae-short-cont-lr1e6-q64d96-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
OUTPUT_BASE="${OUTPUT_BASE:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-b5_step1500,/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt b2_step6000,/home/huoju/leask/runs/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt b5_step2500,/home/huoju/leask/runs/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt}"

TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-40}"
TRAIN_ST_AFTER="${TRAIN_ST_AFTER:-1}"
LR="${LR:-1.0e-6}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
CANDIDATE_K="${CANDIDATE_K:-160}"
N_FEATURES="${N_FEATURES:-16384}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-64}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
MAX_TRAIN_ROWS="${MAX_TRAIN_ROWS:-0}"
MAX_EVAL_ROWS="${MAX_EVAL_ROWS:-0}"
SEED="${SEED:-43003}"
TORCH_COMPILE="${TORCH_COMPILE:-off}"
TORCH_COMPILE_MODE="${TORCH_COMPILE_MODE:-reduce-overhead}"
FORCE="${FORCE:-0}"

SAE_SCORE_MODE="${SAE_SCORE_MODE:-latent_bm25}"
M310_LATENT_SCORE_WEIGHT="${M310_LATENT_SCORE_WEIGHT:-1.0}"
M310_SPARSE_DOT_WEIGHT="${M310_SPARSE_DOT_WEIGHT:-0.1}"
LATENT_BM25_K1="${LATENT_BM25_K1:-1.2}"
LATENT_BM25_B="${LATENT_BM25_B:-0.0}"
LATENT_BM25_IDF_GAMMA="${LATENT_BM25_IDF_GAMMA:-1.0}"
LATENT_BM25_TF_TRANSFORM="${LATENT_BM25_TF_TRANSFORM:-binary}"
LATENT_BM25_QUERY_TRANSFORM="${LATENT_BM25_QUERY_TRANSFORM:-raw}"
LATENT_BM25_LENGTH_MODE="${LATENT_BM25_LENGTH_MODE:-l0}"
LATENT_BM25_IDF_SOURCE="${LATENT_BM25_IDF_SOURCE:-ema}"
LATENT_BM25_IDF_EMA_DECAY="${LATENT_BM25_IDF_EMA_DECAY:-0.95}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}" "${OUTPUT_BASE}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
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

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint <<<"${spec}"
  if [[ -z "${label}" || -z "${checkpoint}" || ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint in CHECKPOINT_SPECS entry: ${spec}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q3 SAE-only short continuation start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_base=${OUTPUT_BASE}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "steps=${TRAIN_STEPS} save_steps=${TRAIN_SAVE_STEPS} eval_every=${TRAIN_EVAL_EVERY}"
echo "lr=${LR} batch=${TRAIN_BATCH_SIZE} qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "primary_loss_score=semantic selection_score=semantic scorer=${SAE_SCORE_MODE}"
echo "pair_loss=0 safe_pair_root_empty=1"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log=${LOG_PATH}"

mkdir -p "${OUTPUT_BASE}"

run_one() {
  local label="\$1"
  local checkpoint="\$2"
  local run_name="${RUN_NAME}_\${label}"
  local output_dir="${OUTPUT_BASE}/\${label}"
  local summary_path="\${output_dir}/bm25sae_stageb_summary.json"
  local container="${SESSION_NAME}_\${label}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${summary_path}" ]]; then
    echo "== \$(date -Is) skip completed label=\${label} summary=\${summary_path} =="
    return
  fi

  echo "== \$(date -Is) start label=\${label} checkpoint=\${checkpoint} =="
  mkdir -p "\${output_dir}"
  docker rm -f "\${container}" >/dev/null 2>&1 || true

  docker_cmd=(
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
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src"
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
    -v "${REPO_ROOT}:${REPO_ROOT}"
    -w "${REPO_ROOT}"
    "${IMAGE}"
    python3 scripts/research_sae_m130_bm25sae_stage_b_train.py
      --train-root "${TRAIN_ROOT}"
      --eval-root "${EVAL_ROOT}"
      --init-checkpoint "\${checkpoint}"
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
      --max-train-rows "${MAX_TRAIN_ROWS}"
      --max-eval-rows "${MAX_EVAL_ROWS}"
      --lr "${LR}"
      --device cuda
      --amp-dtype bf16
      --matmul-precision high
      --optimizer-fused auto
      --torch-compile "${TORCH_COMPILE}"
      --torch-compile-mode "${TORCH_COMPILE_MODE}"
      --freeze-fusion-scales
      --initial-sae-scale 1.0
      --initial-bm25-scale 1.0e-6
      --fusion-bm25-mode additive
      --primary-loss-score semantic
      --selection-score semantic
      --sae-score-mode "${SAE_SCORE_MODE}"
      --m310-latent-score-weight "${M310_LATENT_SCORE_WEIGHT}"
      --m310-sparse-dot-weight "${M310_SPARSE_DOT_WEIGHT}"
      --latent-bm25-tf-transform "${LATENT_BM25_TF_TRANSFORM}"
      --latent-bm25-query-transform "${LATENT_BM25_QUERY_TRANSFORM}"
      --latent-bm25-length-mode "${LATENT_BM25_LENGTH_MODE}"
      --latent-bm25-k1 "${LATENT_BM25_K1}"
      --latent-bm25-b "${LATENT_BM25_B}"
      --latent-bm25-idf-gamma "${LATENT_BM25_IDF_GAMMA}"
      --latent-bm25-idf-source "${LATENT_BM25_IDF_SOURCE}"
      --latent-bm25-idf-ema-decay "${LATENT_BM25_IDF_EMA_DECAY}"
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
      --loss-high-df-regularization 0.0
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
      --checkpoint-stage stage_b_q3_strict_sae_only_short_cont
      --lineage "Q3 strict SAE-only short continuation from \${label}; H160 clean CE root; pair loss disabled"
      --experiment-stage Q3.3
      --stage-b-rows-label "q3:q2_sae_train_root_v0:strict_sae_only:\${label}"
  )

  printf 'docker_command='
  printf '%q ' "\${docker_cmd[@]}"
  printf '\\n'
  "\${docker_cmd[@]}"
  echo "== \$(date -Is) done label=\${label} =="
}

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint <<<"\${spec}"
  run_one "\${label}" "\${checkpoint}"
done

echo "==== Q3 SAE-only short continuation done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"
PID="$(tmux list-panes -t "${SESSION_NAME}" -F '#{pane_pid}' | head -n 1)"
echo "started tmux session=${SESSION_NAME} pid=${PID} log=${LOG_PATH} output_base=${OUTPUT_BASE}"
