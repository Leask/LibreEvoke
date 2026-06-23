#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B2 main clean CE run on GPU0.
#
# Selected after B1 full-corpus smoke:
#   A1-best init + H160 clean + q64/d96 + B-m310 fixed profile.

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
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${A1_CHECKPOINT}}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1}"
RUN_LABEL="${RUN_LABEL:-Q2 Stage-B B2 main clean CE}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"

TRAIN_STEPS="${TRAIN_STEPS:-9000}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-40}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500,750,1000,1500,2000,3000,4000,5000,6000,7000,8000,9000}"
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
SPARSE_WEIGHT="${SPARSE_WEIGHT:-1.0}"
BM25_WEIGHT="${BM25_WEIGHT:-0.75}"
SPARSE_DOT_IDF_MODE="${SPARSE_DOT_IDF_MODE:-none}"
SPARSE_DOT_IDF_GAMMA="${SPARSE_DOT_IDF_GAMMA:-0.0}"
LOSS_HIGH_DF_REGULARIZATION="${LOSS_HIGH_DF_REGULARIZATION:-0.0}"
HIGH_DF_REGULARIZATION_THRESHOLD="${HIGH_DF_REGULARIZATION_THRESHOLD:-0.12}"
FORCE="${FORCE:-0}"
CHECKPOINT_STAGE="${CHECKPOINT_STAGE:-stage_b_clean_ce_q2_b2}"
LINEAGE="${LINEAGE:-Q2 Stage-B B2 main clean CE from A1-anneal best, B-m310 profile}"
EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Q2-StageB-B2}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q2-stageb-b2:h160-clean:a1-init:b-m310}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${INIT_CHECKPOINT}" \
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

if [[ "${FORCE}" != "1" && -s "${OUTPUT_DIR}/bm25sae_stageb_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_DIR}/bm25sae_stageb_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== ${RUN_LABEL} start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "profile=B-m310 sparse_weight=${SPARSE_WEIGHT} bm25_weight=${BM25_WEIGHT}"
echo "sparse_dot_idf_mode=${SPARSE_DOT_IDF_MODE} gamma=${SPARSE_DOT_IDF_GAMMA}"
echo "loss_high_df_regularization=${LOSS_HIGH_DF_REGULARIZATION} threshold=${HIGH_DF_REGULARIZATION_THRESHOLD}"
echo "save_steps=${TRAIN_SAVE_STEPS}"
echo "torch_compile=${TORCH_COMPILE} mode=${TORCH_COMPILE_MODE}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

mkdir -p "${OUTPUT_DIR}"
container="${SESSION_NAME}_train"
container="\${container//[^A-Za-z0-9_]/_}"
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
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src"
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
  -v "${REPO_ROOT}:${REPO_ROOT}"
  -w "${REPO_ROOT}"
  "${IMAGE}"
  python3 scripts/research_sae_m130_bm25sae_stage_b_train.py
    --train-root "${TRAIN_ROOT}"
    --eval-root "${EVAL_ROOT}"
    --init-checkpoint "${INIT_CHECKPOINT}"
    --run-name "${RUN_NAME}"
    --checkpoint-id "${RUN_NAME}"
    --output-dir "${OUTPUT_DIR}"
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
    --initial-bm25-scale "${BM25_WEIGHT}"
    --fusion-bm25-mode additive
    --sae-score-mode m310_latent_plus_sparse_dot
    --m310-latent-score-weight 1.0
    --m310-sparse-dot-weight "${SPARSE_WEIGHT}"
    --sparse-dot-idf-mode "${SPARSE_DOT_IDF_MODE}"
    --sparse-dot-idf-gamma "${SPARSE_DOT_IDF_GAMMA}"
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
    --loss-high-df-regularization "${LOSS_HIGH_DF_REGULARIZATION}"
    --high-df-regularization-threshold "${HIGH_DF_REGULARIZATION_THRESHOLD}"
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
    --checkpoint-stage "${CHECKPOINT_STAGE}"
    --lineage "${LINEAGE}"
    --experiment-stage "${EXPERIMENT_STAGE}"
    --stage-b-rows-label "${STAGE_B_ROWS_LABEL}"
)

printf 'docker_command='
printf '%q ' "\${docker_cmd[@]}"
printf '\\n'
"\${docker_cmd[@]}"

echo "==== ${RUN_LABEL} done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
