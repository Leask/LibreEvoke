#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s37a-noop-bm25free_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s37a_noop_bm25free_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s37-noop-bm25free-v1/${RUN_NAME}}"
OOD_OUTPUT_ROOT="${OOD_OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}_ood}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

S34A_DATA_ROOT="${S34A_DATA_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-bm25free-balanced-full-v1/data/ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z}"
TRAIN_ROOT="${TRAIN_ROOT:-${S34A_DATA_ROOT}/candidate_roots/mixed7_train_balanced_full_bm25free}"
EVAL_ROOT="${EVAL_ROOT:-${S34A_DATA_ROOT}/candidate_roots/mixed7_holdout_balanced_full_bm25free}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

OOD_PACKAGE_ROOT="${OOD_PACKAGE_ROOT:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z}"
OOD_VALIDATION_ROOT="${OOD_VALIDATION_ROOT:-${OOD_PACKAGE_ROOT}/validation/candidate_roots/q1_pplx_gate_dev}"
OOD_TEST_ROOT="${OOD_TEST_ROOT:-${OOD_PACKAGE_ROOT}/test/candidate_roots/q1_pplx_gate_dev}"
S31_BASELINE_JSONL="${S31_BASELINE_JSONL:-${RUNS_ROOT}/rankstage-l2-s33-ood-instability-analysis-v1/s31_mixed7_balanced/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl}"
S31_BM25_SCORING_JSONL="${S31_BM25_SCORING_JSONL:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/s36_scoring_ablation_20260708T040613Z/s31_mixed7_balanced_bm25/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl}"
S34A_JSONL="${S34A_JSONL:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s34a-bm25free-balanced-full_20260708T043115Z_ood/best_ood_failure_audit/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl}"

CANDIDATE_K="${CANDIDATE_K:-20}"
TRAIN_STEPS="${TRAIN_STEPS:-6000}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}"
EVAL_EVERY="${EVAL_EVERY:-250}"
LR="${LR:-1.0e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1.0e-4}"
ATOM_DIM="${ATOM_DIM:-96}"
POOL_TOPK="${POOL_TOPK:-128}"
D_MODEL="${D_MODEL:-256}"
TRANSFORMER_LAYERS="${TRANSFORMER_LAYERS:-4}"
TRANSFORMER_HEADS="${TRANSFORMER_HEADS:-8}"
TRANSFORMER_FFN="${TRANSFORMER_FFN:-768}"
DROPOUT="${DROPOUT:-0.10}"
BASE_BM25_WEIGHT="${BASE_BM25_WEIGHT:-0.0}"
SCALAR_ABLATION="${SCALAR_ABLATION:-bm25}"
DELTA_ACTIVATION="${DELTA_ACTIVATION:-tanh}"
DELTA_SCALE="${DELTA_SCALE:-1.0}"
LOSS_MULTI_CE="${LOSS_MULTI_CE:-0.35}"
LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.35}"
LOSS_TEACHER_RANK_PAIRWISE="${LOSS_TEACHER_RANK_PAIRWISE:-0.10}"
LOSS_M6E_NOHARM="${LOSS_M6E_NOHARM:-0.10}"
LOSS_BM25_NOHARM="${LOSS_BM25_NOHARM:-0.0}"
LOSS_ORIGINAL_NOHARM="${LOSS_ORIGINAL_NOHARM:-0.03}"
LOSS_DELTA_L1="${LOSS_DELTA_L1:-0.002}"
LOSS_NOOP_TOP1_PRESERVE="${LOSS_NOOP_TOP1_PRESERVE:-0.25}"
LOSS_NOOP_DELTA_L1="${LOSS_NOOP_DELTA_L1:-0.05}"
TEACHER_LOSS_NOOP_WEIGHT="${TEACHER_LOSS_NOOP_WEIGHT:-0.0}"
NOOP_MARGIN="${NOOP_MARGIN:-0.10}"
NOOP_TOP_NEGATIVES="${NOOP_TOP_NEGATIVES:-16}"
SELECTION_AGGREGATE="${SELECTION_AGGREGATE:-source_family_macro}"
SELECTION_MIN_GROUP_ROWS="${SELECTION_MIN_GROUP_ROWS:-20}"
SEED="${SEED:-43170}"
SAVE_STEPS="${SAVE_STEPS:-500,1000,1500,2000,3000,4000,5000,6000}"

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
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${INIT_CHECKPOINT}" \
  "${OOD_VALIDATION_ROOT}/candidate_rows.jsonl" \
  "${OOD_TEST_ROOT}/candidate_rows.jsonl" \
  "${S31_BASELINE_JSONL}" \
  "${S31_BM25_SCORING_JSONL}" \
  "${S34A_JSONL}" \
  "${REPO_ROOT}/scripts/train_rankstage_l2_atom_transformer_reranker.py" \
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

mkdir -p "${OUTPUT_ROOT}" "${OOD_OUTPUT_ROOT}"
echo "==== RankStage-L2 S37a no-op BM25-free start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "ood_output_root=${OOD_OUTPUT_ROOT}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "arch=atom_dim:${ATOM_DIM} pool_topk:${POOL_TOPK} d_model:${D_MODEL} layers:${TRANSFORMER_LAYERS} heads:${TRANSFORMER_HEADS} ffn:${TRANSFORMER_FFN} dropout:${DROPOUT}"
echo "scalar_ablation=${SCALAR_ABLATION}"
echo "losses=multi_ce:${LOSS_MULTI_CE} teacher_kl:${LOSS_TEACHER_KL} teacher_rank:${LOSS_TEACHER_RANK_PAIRWISE} m6e_noharm:${LOSS_M6E_NOHARM} original_noharm:${LOSS_ORIGINAL_NOHARM} delta_l1:${LOSS_DELTA_L1} noop_top1:${LOSS_NOOP_TOP1_PRESERVE} noop_delta:${LOSS_NOOP_DELTA_L1} teacher_noop_weight:${TEACHER_LOSS_NOOP_WEIGHT}"
echo "noop=margin:${NOOP_MARGIN} top_negatives:${NOOP_TOP_NEGATIVES}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

train_container="${SESSION_NAME}_train"
train_container="\${train_container//[^A-Za-z0-9_]/_}"
docker rm -f "\${train_container}" >/dev/null 2>&1 || true
echo "[train] \$(date -Is)"
docker run --rm \\
  --name "\${train_container}" \\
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
    --init-checkpoint "${INIT_CHECKPOINT}" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --steps "${TRAIN_STEPS}" \\
    --batch-size "${TRAIN_BATCH_SIZE}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --lr "${LR}" \\
    --weight-decay "${WEIGHT_DECAY}" \\
    --atom-dim "${ATOM_DIM}" \\
    --pool-topk "${POOL_TOPK}" \\
    --d-model "${D_MODEL}" \\
    --transformer-layers "${TRANSFORMER_LAYERS}" \\
    --transformer-heads "${TRANSFORMER_HEADS}" \\
    --transformer-ffn "${TRANSFORMER_FFN}" \\
    --dropout "${DROPOUT}" \\
    --base-bm25-weight "${BASE_BM25_WEIGHT}" \\
    --scalar-ablation "${SCALAR_ABLATION}" \\
    --delta-activation "${DELTA_ACTIVATION}" \\
    --delta-scale "${DELTA_SCALE}" \\
    --loss-multi-ce "${LOSS_MULTI_CE}" \\
    --loss-teacher-kl "${LOSS_TEACHER_KL}" \\
    --loss-teacher-rank-pairwise "${LOSS_TEACHER_RANK_PAIRWISE}" \\
    --loss-m6e-noharm "${LOSS_M6E_NOHARM}" \\
    --loss-bm25-noharm "${LOSS_BM25_NOHARM}" \\
    --loss-original-noharm "${LOSS_ORIGINAL_NOHARM}" \\
    --loss-delta-l1 "${LOSS_DELTA_L1}" \\
    --loss-noop-top1-preserve "${LOSS_NOOP_TOP1_PRESERVE}" \\
    --loss-noop-delta-l1 "${LOSS_NOOP_DELTA_L1}" \\
    --teacher-loss-noop-weight "${TEACHER_LOSS_NOOP_WEIGHT}" \\
    --noop-margin "${NOOP_MARGIN}" \\
    --noop-top-negatives "${NOOP_TOP_NEGATIVES}" \\
    --selection-label head_model \\
    --selection-metric ndcg@20 \\
    --selection-aggregate "${SELECTION_AGGREGATE}" \\
    --selection-min-group-rows "${SELECTION_MIN_GROUP_ROWS}" \\
    --eval-every "${EVAL_EVERY}" \\
    --save-checkpoint-steps "${SAVE_STEPS}" \\
    --seed "${SEED}" \\
    --device cuda \\
    --indexed-doc-bank

if [[ ! -s "${OUTPUT_ROOT}/rankstage_l2_atom_transformer_best.pt" ]]; then
  echo "missing best checkpoint after train" >&2
  exit 2
fi

ood_container="${SESSION_NAME}_ood"
ood_container="\${ood_container//[^A-Za-z0-9_]/_}"
docker rm -f "\${ood_container}" >/dev/null 2>&1 || true
echo "[ood_failure_audit] \$(date -Is)"
docker run --rm \\
  --name "\${ood_container}" \\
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
    --head-checkpoint "${OUTPUT_ROOT}/rankstage_l2_atom_transformer_best.pt" \\
    --init-checkpoint "${INIT_CHECKPOINT}" \\
    --candidate-root "${OOD_VALIDATION_ROOT}" \\
    --candidate-root "${OOD_TEST_ROOT}" \\
    --output-dir "${OOD_OUTPUT_ROOT}/best_ood_failure_audit" \\
    --run-name "${RUN_NAME}_best_ood_failure_audit" \\
    --candidate-k "${CANDIDATE_K}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --top-n 100 \\
    --scalar-ablation "${SCALAR_ABLATION}" \\
    --device cuda

echo "[closure_summary] \$(date -Is)"
python3 "${REPO_ROOT}/scripts/summarize_rankstage_l2_ood_closure.py" \\
  --input "s31_baseline=${S31_BASELINE_JSONL}" \\
  --input "s31_zero_bm25_scoring=${S31_BM25_SCORING_JSONL}" \\
  --input "s34a_bm25free=${S34A_JSONL}" \\
  --input "s37a_noop_bm25free=${OOD_OUTPUT_ROOT}/best_ood_failure_audit/rankstage_l2_atom_transformer_ood_per_query_deltas.jsonl" \\
  --output-dir "${OOD_OUTPUT_ROOT}/closure_summary" \\
  --run-name "${RUN_NAME}_closure" \\
  --major-family-min-rows 20

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 S37a no-op BM25-free done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
echo "ood_output_root=${OOD_OUTPUT_ROOT}"
