#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s24a-m6e-atom-transformer-local20_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s24a_atom_transformer_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s24-atom-transformer-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

SOURCE_RUN_ROOT="${SOURCE_RUN_ROOT:-${RUNS_ROOT}/rankstage-l2-s20-atom-v1/ii42-rankstage-l2-s20a-atom-local20-qwen4-b2recall020-smoke_20260707T002859Z}"
TRAIN_ROOT="${TRAIN_ROOT:-${SOURCE_RUN_ROOT}/candidate_roots/train_local20}"
EVAL_ROOT="${EVAL_ROOT:-${SOURCE_RUN_ROOT}/candidate_roots/validation_local20}"
TEST_ROOT="${TEST_ROOT:-${SOURCE_RUN_ROOT}/candidate_roots/test_local20}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

CANDIDATE_K="${CANDIDATE_K:-20}"
TRAIN_STEPS="${TRAIN_STEPS:-1000}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
EVAL_EVERY="${EVAL_EVERY:-100}"
MAX_TRAIN_ROWS="${MAX_TRAIN_ROWS:-0}"
MAX_EVAL_ROWS="${MAX_EVAL_ROWS:-0}"
LR="${LR:-1.0e-3}"
ATOM_DIM="${ATOM_DIM:-64}"
POOL_TOPK="${POOL_TOPK:-96}"
D_MODEL="${D_MODEL:-128}"
TRANSFORMER_LAYERS="${TRANSFORMER_LAYERS:-2}"
TRANSFORMER_HEADS="${TRANSFORMER_HEADS:-4}"
TRANSFORMER_FFN="${TRANSFORMER_FFN:-256}"
DROPOUT="${DROPOUT:-0.10}"
BASE_BM25_WEIGHT="${BASE_BM25_WEIGHT:-0.45}"
LOSS_MULTI_CE="${LOSS_MULTI_CE:-0.65}"
LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.25}"
LOSS_TEACHER_RANK_PAIRWISE="${LOSS_TEACHER_RANK_PAIRWISE:-0.10}"
LOSS_M6E_NOHARM="${LOSS_M6E_NOHARM:-0.05}"
LOSS_BM25_NOHARM="${LOSS_BM25_NOHARM:-0.05}"
LOSS_ORIGINAL_NOHARM="${LOSS_ORIGINAL_NOHARM:-0.02}"
LOSS_DELTA_L1="${LOSS_DELTA_L1:-0.01}"
SEED="${SEED:-42410}"
SAVE_STEPS="${SAVE_STEPS:-500,1000}"
SELECTION_LABEL="${SELECTION_LABEL:-head_model}"
SELECTION_METRIC="${SELECTION_METRIC:-ndcg@20}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/rankstage_l2_atom_transformer_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/rankstage_l2_atom_transformer_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${TRAIN_ROOT}/candidate_rows.jsonl" \
  "${TRAIN_ROOT}/queries.jsonl" \
  "${TRAIN_ROOT}/documents.jsonl" \
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${EVAL_ROOT}/queries.jsonl" \
  "${EVAL_ROOT}/documents.jsonl" \
  "${TEST_ROOT}/candidate_rows.jsonl" \
  "${TEST_ROOT}/queries.jsonl" \
  "${TEST_ROOT}/documents.jsonl" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/train_rankstage_l2_atom_transformer_reranker.py"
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
echo "==== RankStage-L2 S24a atom transformer start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "source_run_root=${SOURCE_RUN_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "test_root=${TEST_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "arch=atom_dim:${ATOM_DIM} pool_topk:${POOL_TOPK} d_model:${D_MODEL} layers:${TRANSFORMER_LAYERS} heads:${TRANSFORMER_HEADS} ffn:${TRANSFORMER_FFN} dropout:${DROPOUT}"
echo "base_bm25_weight=${BASE_BM25_WEIGHT}"
echo "losses=multi_ce:${LOSS_MULTI_CE} teacher_kl:${LOSS_TEACHER_KL} teacher_rank:${LOSS_TEACHER_RANK_PAIRWISE} m6e_noharm:${LOSS_M6E_NOHARM} bm25_noharm:${LOSS_BM25_NOHARM} original_noharm:${LOSS_ORIGINAL_NOHARM} delta_l1:${LOSS_DELTA_L1}"
echo "selection=${SELECTION_LABEL}.${SELECTION_METRIC}"
echo "max_train_rows=${MAX_TRAIN_ROWS} max_eval_rows=${MAX_EVAL_ROWS}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

container="${SESSION_NAME}_train"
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
  python3 scripts/train_rankstage_l2_atom_transformer_reranker.py \\
    --train-root "${TRAIN_ROOT}" \\
    --eval-root "${EVAL_ROOT}" \\
    --test-root "${TEST_ROOT}" \\
    --init-checkpoint "${INIT_CHECKPOINT}" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --steps "${TRAIN_STEPS}" \\
    --batch-size "${TRAIN_BATCH_SIZE}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --lr "${LR}" \\
    --atom-dim "${ATOM_DIM}" \\
    --pool-topk "${POOL_TOPK}" \\
    --d-model "${D_MODEL}" \\
    --transformer-layers "${TRANSFORMER_LAYERS}" \\
    --transformer-heads "${TRANSFORMER_HEADS}" \\
    --transformer-ffn "${TRANSFORMER_FFN}" \\
    --dropout "${DROPOUT}" \\
    --base-bm25-weight "${BASE_BM25_WEIGHT}" \\
    --loss-multi-ce "${LOSS_MULTI_CE}" \\
    --loss-teacher-kl "${LOSS_TEACHER_KL}" \\
    --loss-teacher-rank-pairwise "${LOSS_TEACHER_RANK_PAIRWISE}" \\
    --loss-m6e-noharm "${LOSS_M6E_NOHARM}" \\
    --loss-bm25-noharm "${LOSS_BM25_NOHARM}" \\
    --loss-original-noharm "${LOSS_ORIGINAL_NOHARM}" \\
    --loss-delta-l1 "${LOSS_DELTA_L1}" \\
    --selection-label "${SELECTION_LABEL}" \\
    --selection-metric "${SELECTION_METRIC}" \\
    --eval-every "${EVAL_EVERY}" \\
    --save-checkpoint-steps "${SAVE_STEPS}" \\
    --max-train-rows "${MAX_TRAIN_ROWS}" \\
    --max-eval-rows "${MAX_EVAL_ROWS}" \\
    --seed "${SEED}" \\
    --device cuda \\
    --indexed-doc-bank

echo "==== RankStage-L2 S24a atom transformer done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
