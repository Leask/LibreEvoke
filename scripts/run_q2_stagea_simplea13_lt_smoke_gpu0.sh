#!/usr/bin/env bash
set -Eeuo pipefail

# Q2-StageA-SimpleA13-LT smoke launcher.
#
# Starts exactly one detached tmux run by default. Use RUN_ID=a0-direct,
# RUN_ID=a1-anneal, RUN_ID=a2-a13lite, a2-s1-oldonly-ce,
# a2-pi-tail, or a2-pi-recovery.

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
RUN_SUFFIX="${RUN_SUFFIX:-v1}"
CANDIDATE_K="${CANDIDATE_K:-160}"
N_FEATURES="${N_FEATURES:-16384}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-64}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
TRAIN_STEPS="${TRAIN_STEPS:-2000}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500,1000,1500,2000}"
TRAIN_ST_AFTER="${TRAIN_ST_AFTER:-1}"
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
LINEAGE="${LINEAGE:-}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-}"

case "${RUN_ID}" in
  a0-direct)
    RUN_NAME="ii42-q2-stagea-simplea13-lt-a0-direct-b${TRAIN_STEPS}-${RUN_SUFFIX}"
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.0}"
    ;;
  a1-anneal)
    RUN_NAME="ii42-q2-stagea-simplea13-lt-a1-anneal-b${TRAIN_STEPS}-${RUN_SUFFIX}"
    ACTIVE_K_SCHEDULE="linear"
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.0}"
    ;;
  a2-a13lite)
    RUN_NAME="ii42-q2-stagea-simplea13-lt-a2-a13lite-b${TRAIN_STEPS}-${RUN_SUFFIX}"
    ACTIVE_K_SCHEDULE="linear"
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.01}"
    OLD_ONLY_AUX_ROOT="${OLD_ONLY_AUX_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m330-teacher-v2-a11latest-v1}"
    OLD_ONLY_AUX_BATCH_SIZE="${OLD_ONLY_AUX_BATCH_SIZE:-4}"
    ;;
  a2-s1-oldonly-ce)
    RUN_NAME="ii42-q2-stagea-a2-s1-oldonly-ce-b${TRAIN_STEPS}-${RUN_SUFFIX}"
    ACTIVE_K_SCHEDULE="linear"
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.0}"
    OLD_ONLY_AUX_BATCH_SIZE="${OLD_ONLY_AUX_BATCH_SIZE:-0}"
    LINEAGE="${LINEAGE:-Q2-StageA A2-S1 old-only integrated root CE-only from scratch}"
    STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q2-stagea-a2-strong:h160-q96oldonly-fns-ce}"
    ;;
  a2-pi-tail)
    RUN_NAME="ii42-q2-stagea-a2-pi-tail-b${TRAIN_STEPS}-${RUN_SUFFIX}"
    ACTIVE_K_SCHEDULE="none"
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.0}"
    OLD_ONLY_AUX_BATCH_SIZE="${OLD_ONLY_AUX_BATCH_SIZE:-0}"
    LINEAGE="${LINEAGE:-Q2-StageA A2-PI tail from A1-best + old-positive injection H160 root}"
    STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q2-stagea-a2-pi:oldpos-inject-h160}"
    ;;
  a2-pi-recovery)
    RUN_NAME="ii42-q2-stagea-a2-pi-recovery-b${TRAIN_STEPS}-${RUN_SUFFIX}"
    ACTIVE_K_SCHEDULE="none"
    LOSS_OLD_ONLY_PAIRWISE="${LOSS_OLD_ONLY_PAIRWISE:-0.0}"
    OLD_ONLY_AUX_BATCH_SIZE="${OLD_ONLY_AUX_BATCH_SIZE:-0}"
    LINEAGE="${LINEAGE:-Q2-StageA A2-PI clean recovery from best A2-PI tail checkpoint}"
    STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q2-stagea-a2-pi:clean-h160-recovery}"
    ;;
  *)
    echo "unsupported RUN_ID=${RUN_ID}; use a0-direct, a1-anneal, a2-a13lite, a2-s1-oldonly-ce, a2-pi-tail, or a2-pi-recovery" >&2
    exit 2
    ;;
esac
LINEAGE="${LINEAGE:-Q2-StageA-SimpleA13-LT ${RUN_ID} from scratch + Q1-DATA H160 clean}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q2-stagea-simplea13-lt:q1-h160-clean}"

OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q2 Stage-A SimpleA13-LT smoke start \$(date -Is) ===="
echo "run_id=${RUN_ID}"
echo "run_name=${RUN_NAME}"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "output_dir=${OUTPUT_DIR}"
echo "log_path=${LOG_PATH}"
echo "active_k_schedule=${ACTIVE_K_SCHEDULE}"
echo "query_feature_k=${QUERY_FEATURE_K} doc_feature_k=${DOC_FEATURE_K}"
echo "schedule_start=${SCHEDULE_QUERY_START}/${SCHEDULE_DOC_START}"
echo "schedule_end=${SCHEDULE_QUERY_END}/${SCHEDULE_DOC_END}"
echo "loss_old_only_pairwise=${LOSS_OLD_ONLY_PAIRWISE}"
echo "old_only_aux_root=${OLD_ONLY_AUX_ROOT}"
echo "old_only_aux_candidate_k=${OLD_ONLY_AUX_CANDIDATE_K}"
echo "old_only_aux_batch_size=${OLD_ONLY_AUX_BATCH_SIZE}"
echo "torch_compile=${TORCH_COMPILE} mode=${TORCH_COMPILE_MODE}"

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

INIT_ARGS=()
if [[ -n "${INIT_CHECKPOINT}" ]]; then
  if [[ ! -s "${INIT_CHECKPOINT}" ]]; then
    echo "missing init checkpoint: ${INIT_CHECKPOINT}" >&2
    exit 1
  fi
  INIT_ARGS+=(--init-checkpoint "${INIT_CHECKPOINT}")
fi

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

DOCKER_CMD=(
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
    "\${INIT_ARGS[@]}"
    --run-name "${RUN_NAME}"
    --checkpoint-id "${RUN_NAME}"
    --output-dir "${OUTPUT_DIR}"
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
    --latent-bm25-idf-snapshot-every "${TRAIN_EVAL_EVERY}"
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
    --eval-every "${TRAIN_EVAL_EVERY}"
    --save-checkpoint-steps "${TRAIN_SAVE_STEPS}"
    --no-initial-eval
    --seed "${SEED}"
    --checkpoint-prefix bm25sae_stagea
    --summary-filename bm25sae_stagea_summary.json
    --checkpoint-stage stage_a_retrieval_native_candidate_ce
    --lineage "${LINEAGE}"
    --experiment-stage Q2-StageA
    --stage-b-rows-label "${STAGE_B_ROWS_LABEL}"
    "\${EXTRA_ARGS[@]}"
)

printf 'docker_command='
printf '%q ' "\${DOCKER_CMD[@]}"
printf '\\n'
"\${DOCKER_CMD[@]}"
echo "==== Q2 Stage-A SimpleA13-LT smoke done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "run_id=${RUN_ID}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output=${OUTPUT_DIR}"
