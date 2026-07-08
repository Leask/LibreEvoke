#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
GPU_DEVICE="${GPU_DEVICE:-0}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s63-s64-infra-smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s63_s64_infra_smoke_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
VPACK_ROOT="${VPACK_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-vpack-v0-v6_20260708T1650Z/candidate_roots}"
TRAIN_ROOT="${TRAIN_ROOT:-${VPACK_ROOT}/V2_positive_position_stratified}"
EVAL_ROOT="${EVAL_ROOT:-${VPACK_ROOT}/V3_base_teacher_agree_noop}"

CANDIDATE_K="${CANDIDATE_K:-20}"
TRAIN_STEPS="${TRAIN_STEPS:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
MAX_TRAIN_ROWS="${MAX_TRAIN_ROWS:-64}"
MAX_EVAL_ROWS="${MAX_EVAL_ROWS:-64}"
EVAL_EVERY="${EVAL_EVERY:-1}"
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
LOSS_TEACHER_POSITIVE_CE="${LOSS_TEACHER_POSITIVE_CE:-0.0}"
LOSS_TEACHER_RANK_PAIRWISE="${LOSS_TEACHER_RANK_PAIRWISE:-0.10}"
LOSS_M6E_NOHARM="${LOSS_M6E_NOHARM:-0.10}"
LOSS_BM25_NOHARM="${LOSS_BM25_NOHARM:-0.0}"
LOSS_ORIGINAL_NOHARM="${LOSS_ORIGINAL_NOHARM:-0.03}"
LOSS_DELTA_L1="${LOSS_DELTA_L1:-0.002}"
LOSS_NOOP_TOP1_PRESERVE="${LOSS_NOOP_TOP1_PRESERVE:-0.25}"
LOSS_NOOP_DELTA_L1="${LOSS_NOOP_DELTA_L1:-0.05}"
LOSS_QREL_PAIRWISE="${LOSS_QREL_PAIRWISE:-0.0}"
QREL_PAIRWISE_TOP_NEGATIVES="${QREL_PAIRWISE_TOP_NEGATIVES:-16}"
LOSS_GUARDED_QREL_PAIRWISE="${LOSS_GUARDED_QREL_PAIRWISE:-0.0}"
GUARDED_QREL_TOP_NEGATIVES="${GUARDED_QREL_TOP_NEGATIVES:-16}"
GUARDED_QREL_MARGIN="${GUARDED_QREL_MARGIN:-0.05}"
GUARDED_QREL_ACTIONS="${GUARDED_QREL_ACTIONS:-}"
GUARDED_QREL_LABEL_SOURCES="${GUARDED_QREL_LABEL_SOURCES:-human_qrel,weak_qrel,qrel_train}"
GUARDED_QREL_POSITIVE_POSITIONS="${GUARDED_QREL_POSITIVE_POSITIONS:-}"
GUARDED_QREL_SOURCE_FAMILIES="${GUARDED_QREL_SOURCE_FAMILIES:-}"
GUARDED_QREL_LABEL_SOURCE_WEIGHTS="${GUARDED_QREL_LABEL_SOURCE_WEIGHTS:-human_qrel:1.0,qrel_train:1.0,weak_qrel:0.25,unknown:0.0,qwen_teacher_pseudo:0.0,qwen_pseudo:0.0}"
TEACHER_POSITIVE_CE_K="${TEACHER_POSITIVE_CE_K:-1}"
TEACHER_POSITIVE_CE_TEMPERATURE="${TEACHER_POSITIVE_CE_TEMPERATURE:-0.2}"
TEACHER_LOSS_QREL_COMPATIBLE_ONLY="${TEACHER_LOSS_QREL_COMPATIBLE_ONLY:-0}"
TEACHER_LOSS_NOOP_WEIGHT="${TEACHER_LOSS_NOOP_WEIGHT:-0.0}"
NOOP_MASK_SOURCE="${NOOP_MASK_SOURCE:-explicit_or_base_teacher}"
PRESERVE_ANCHOR="${PRESERVE_ANCHOR:-base}"
SAMPLING_POLICY="${SAMPLING_POLICY:-positive_position_balanced}"
SAMPLING_POSITIVE_POSITION_WEIGHTS="${SAMPLING_POSITIVE_POSITION_WEIGHTS:-positive@0:0.30,positive@1-4:0.25,positive@5-9:0.20,positive@10-19:0.15,positive@20+:0.05,none:0.05}"
SAMPLING_ACTION_WEIGHTS="${SAMPLING_ACTION_WEIGHTS:-preserve:0.35,rescue:0.30,reorder_within_topk:0.15,teacher_conflict:0.10,unknown:0.10}"
SAMPLING_GROUP_BALANCED_FIELDS="${SAMPLING_GROUP_BALANCED_FIELDS:-source_family,label_source,positive_position,action}"
ACTION_AWARE_LOSS="${ACTION_AWARE_LOSS:-0}"
ACTION_PRESERVE_CE_WEIGHT="${ACTION_PRESERVE_CE_WEIGHT:-1.0}"
ACTION_PRESERVE_TEACHER_WEIGHT="${ACTION_PRESERVE_TEACHER_WEIGHT:-1.0}"
ACTION_RESCUE_CE_WEIGHT="${ACTION_RESCUE_CE_WEIGHT:-1.0}"
ACTION_RESCUE_TEACHER_WEIGHT="${ACTION_RESCUE_TEACHER_WEIGHT:-1.0}"
ACTION_REORDER_CE_WEIGHT="${ACTION_REORDER_CE_WEIGHT:-1.0}"
ACTION_REORDER_TEACHER_WEIGHT="${ACTION_REORDER_TEACHER_WEIGHT:-1.0}"
ACTION_CONFLICT_CE_WEIGHT="${ACTION_CONFLICT_CE_WEIGHT:-1.0}"
ACTION_CONFLICT_TEACHER_WEIGHT="${ACTION_CONFLICT_TEACHER_WEIGHT:-1.0}"
ACTION_UNKNOWN_CE_WEIGHT="${ACTION_UNKNOWN_CE_WEIGHT:-1.0}"
ACTION_UNKNOWN_TEACHER_WEIGHT="${ACTION_UNKNOWN_TEACHER_WEIGHT:-1.0}"
NOOP_MARGIN="${NOOP_MARGIN:-0.10}"
NOOP_TOP_NEGATIVES="${NOOP_TOP_NEGATIVES:-16}"
SEED="${SEED:-43190}"
SAVE_STEPS="${SAVE_STEPS:-1}"
SELECTION_AGGREGATE="${SELECTION_AGGREGATE:-all}"
SELECTION_MIN_GROUP_ROWS="${SELECTION_MIN_GROUP_ROWS:-1}"
SELECTION_GROUP_PREFIXES="${SELECTION_GROUP_PREFIXES:-family:}"
SELECTION_BASELINE_LABEL="${SELECTION_BASELINE_LABEL:-m6e_atom}"
SELECTION_EVAL_ROOTS="${SELECTION_EVAL_ROOTS:-}"
ROLLBACK_ON_SELECTION_REGRESSION="${ROLLBACK_ON_SELECTION_REGRESSION:-0}"
ROLLBACK_MIN_DELTA="${ROLLBACK_MIN_DELTA:-0.0}"
SELECTION_EVAL_ROOT_LIST=()
if [[ -n "${SELECTION_EVAL_ROOTS}" ]]; then
  # Root paths used here do not contain whitespace.
  SELECTION_EVAL_ROOT_LIST=(${SELECTION_EVAL_ROOTS})
fi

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
  "${REPO_ROOT}/scripts/train_rankstage_l2_atom_transformer_reranker.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done
for root in "${SELECTION_EVAL_ROOT_LIST[@]}"; do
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
selection_eval_root_args=(
$(printf '  --selection-eval-root %q\n' "${SELECTION_EVAL_ROOT_LIST[@]}")
)
action_aware_args=()
if [[ "${ACTION_AWARE_LOSS}" == "1" ]]; then
  action_aware_args+=(--action-aware-loss)
fi
teacher_qrel_args=()
if [[ "${TEACHER_LOSS_QREL_COMPATIBLE_ONLY}" == "1" ]]; then
  teacher_qrel_args+=(--teacher-loss-qrel-compatible-only)
fi
rollback_args=()
if [[ "${ROLLBACK_ON_SELECTION_REGRESSION}" == "1" ]]; then
  rollback_args+=(--rollback-on-selection-regression)
fi
echo "==== RankStage-L2 S63/S64 infra smoke start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} max_train_rows=${MAX_TRAIN_ROWS} max_eval_rows=${MAX_EVAL_ROWS}"
echo "scalar_ablation=${SCALAR_ABLATION} base_bm25_weight=${BASE_BM25_WEIGHT}"
echo "sampling_policy=${SAMPLING_POLICY} sampling_group_fields=${SAMPLING_GROUP_BALANCED_FIELDS}"
echo "noop_mask_source=${NOOP_MASK_SOURCE} preserve_anchor=${PRESERVE_ANCHOR}"
echo "losses=multi_ce:${LOSS_MULTI_CE} teacher_kl:${LOSS_TEACHER_KL} teacher_positive_ce:${LOSS_TEACHER_POSITIVE_CE} teacher_pos_k:${TEACHER_POSITIVE_CE_K} teacher_pos_temp:${TEACHER_POSITIVE_CE_TEMPERATURE} teacher_qrel_only:${TEACHER_LOSS_QREL_COMPATIBLE_ONLY} teacher_rank:${LOSS_TEACHER_RANK_PAIRWISE} qrel_pairwise:${LOSS_QREL_PAIRWISE} qrel_top_neg:${QREL_PAIRWISE_TOP_NEGATIVES} guarded_qrel:${LOSS_GUARDED_QREL_PAIRWISE} guarded_top_neg:${GUARDED_QREL_TOP_NEGATIVES} guarded_margin:${GUARDED_QREL_MARGIN} m6e_noharm:${LOSS_M6E_NOHARM} original_noharm:${LOSS_ORIGINAL_NOHARM} delta_l1:${LOSS_DELTA_L1} noop_top1:${LOSS_NOOP_TOP1_PRESERVE} noop_delta:${LOSS_NOOP_DELTA_L1} teacher_noop_weight:${TEACHER_LOSS_NOOP_WEIGHT}"
echo "guarded_qrel_filters=actions:${GUARDED_QREL_ACTIONS} label_sources:${GUARDED_QREL_LABEL_SOURCES} positive_positions:${GUARDED_QREL_POSITIVE_POSITIONS} source_families:${GUARDED_QREL_SOURCE_FAMILIES} label_source_weights:${GUARDED_QREL_LABEL_SOURCE_WEIGHTS}"
echo "action_aware_loss=${ACTION_AWARE_LOSS} action_ce_weights=preserve:${ACTION_PRESERVE_CE_WEIGHT},rescue:${ACTION_RESCUE_CE_WEIGHT},reorder:${ACTION_REORDER_CE_WEIGHT},conflict:${ACTION_CONFLICT_CE_WEIGHT},unknown:${ACTION_UNKNOWN_CE_WEIGHT}"
echo "action_teacher_weights=preserve:${ACTION_PRESERVE_TEACHER_WEIGHT},rescue:${ACTION_RESCUE_TEACHER_WEIGHT},reorder:${ACTION_REORDER_TEACHER_WEIGHT},conflict:${ACTION_CONFLICT_TEACHER_WEIGHT},unknown:${ACTION_UNKNOWN_TEACHER_WEIGHT}"
echo "selection=label:head_model metric:ndcg@20 aggregate:${SELECTION_AGGREGATE} min_group_rows:${SELECTION_MIN_GROUP_ROWS} prefixes:${SELECTION_GROUP_PREFIXES} baseline:${SELECTION_BASELINE_LABEL}"
echo "selection_eval_roots=${SELECTION_EVAL_ROOTS}"
echo "rollback_on_selection_regression=${ROLLBACK_ON_SELECTION_REGRESSION} rollback_min_delta=${ROLLBACK_MIN_DELTA}"
echo "gpu_policy=GPU${GPU_DEVICE} via docker --gpus device=${GPU_DEVICE} and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

container="${SESSION_NAME}"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true

docker run --rm \\
  --name "\${container}" \\
  --gpus "device=${GPU_DEVICE}" \\
  --shm-size 8g \\
  --ipc=host \\
  --ulimit memlock=-1 \\
  --ulimit stack=67108864 \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=${GPU_DEVICE} \\
  -e PYTHONUNBUFFERED=1 \\
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -w "${REPO_ROOT}" \\
  "${IMAGE}" \\
  python3 scripts/train_rankstage_l2_atom_transformer_reranker.py \\
    --train-root "${TRAIN_ROOT}" \\
    --eval-root "${EVAL_ROOT}" \\
    "\${selection_eval_root_args[@]}" \\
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
    --loss-teacher-positive-ce "${LOSS_TEACHER_POSITIVE_CE}" \\
    --loss-teacher-rank-pairwise "${LOSS_TEACHER_RANK_PAIRWISE}" \\
    --loss-m6e-noharm "${LOSS_M6E_NOHARM}" \\
    --loss-bm25-noharm "${LOSS_BM25_NOHARM}" \\
    --loss-original-noharm "${LOSS_ORIGINAL_NOHARM}" \\
    --loss-delta-l1 "${LOSS_DELTA_L1}" \\
    --loss-noop-top1-preserve "${LOSS_NOOP_TOP1_PRESERVE}" \\
    --loss-noop-delta-l1 "${LOSS_NOOP_DELTA_L1}" \\
    --loss-qrel-pairwise "${LOSS_QREL_PAIRWISE}" \\
    --loss-guarded-qrel-pairwise "${LOSS_GUARDED_QREL_PAIRWISE}" \\
    --qrel-pairwise-top-negatives "${QREL_PAIRWISE_TOP_NEGATIVES}" \\
    --guarded-qrel-top-negatives "${GUARDED_QREL_TOP_NEGATIVES}" \\
    --guarded-qrel-margin "${GUARDED_QREL_MARGIN}" \\
    --guarded-qrel-actions "${GUARDED_QREL_ACTIONS}" \\
    --guarded-qrel-label-sources "${GUARDED_QREL_LABEL_SOURCES}" \\
    --guarded-qrel-positive-positions "${GUARDED_QREL_POSITIVE_POSITIONS}" \\
    --guarded-qrel-source-families "${GUARDED_QREL_SOURCE_FAMILIES}" \\
    --guarded-qrel-label-source-weights "${GUARDED_QREL_LABEL_SOURCE_WEIGHTS}" \\
    --teacher-positive-ce-k "${TEACHER_POSITIVE_CE_K}" \\
    --teacher-positive-ce-temperature "${TEACHER_POSITIVE_CE_TEMPERATURE}" \\
    "\${teacher_qrel_args[@]}" \\
    --teacher-loss-noop-weight "${TEACHER_LOSS_NOOP_WEIGHT}" \\
    "\${action_aware_args[@]}" \\
    --action-preserve-ce-weight "${ACTION_PRESERVE_CE_WEIGHT}" \\
    --action-preserve-teacher-weight "${ACTION_PRESERVE_TEACHER_WEIGHT}" \\
    --action-rescue-ce-weight "${ACTION_RESCUE_CE_WEIGHT}" \\
    --action-rescue-teacher-weight "${ACTION_RESCUE_TEACHER_WEIGHT}" \\
    --action-reorder-ce-weight "${ACTION_REORDER_CE_WEIGHT}" \\
    --action-reorder-teacher-weight "${ACTION_REORDER_TEACHER_WEIGHT}" \\
    --action-conflict-ce-weight "${ACTION_CONFLICT_CE_WEIGHT}" \\
    --action-conflict-teacher-weight "${ACTION_CONFLICT_TEACHER_WEIGHT}" \\
    --action-unknown-ce-weight "${ACTION_UNKNOWN_CE_WEIGHT}" \\
    --action-unknown-teacher-weight "${ACTION_UNKNOWN_TEACHER_WEIGHT}" \\
    --noop-mask-source "${NOOP_MASK_SOURCE}" \\
    --preserve-anchor "${PRESERVE_ANCHOR}" \\
    --sampling-policy "${SAMPLING_POLICY}" \\
    --sampling-positive-position-weights "${SAMPLING_POSITIVE_POSITION_WEIGHTS}" \\
    --sampling-action-weights "${SAMPLING_ACTION_WEIGHTS}" \\
    --sampling-group-balanced-fields "${SAMPLING_GROUP_BALANCED_FIELDS}" \\
    --noop-margin "${NOOP_MARGIN}" \\
    --noop-top-negatives "${NOOP_TOP_NEGATIVES}" \\
    --selection-label head_model \\
    --selection-metric ndcg@20 \\
    --selection-aggregate "${SELECTION_AGGREGATE}" \\
    --selection-min-group-rows "${SELECTION_MIN_GROUP_ROWS}" \\
    --selection-group-prefixes "${SELECTION_GROUP_PREFIXES}" \\
    --selection-baseline-label "${SELECTION_BASELINE_LABEL}" \\
    "\${rollback_args[@]}" \\
    --rollback-min-delta "${ROLLBACK_MIN_DELTA}" \\
    --eval-every "${EVAL_EVERY}" \\
    --save-checkpoint-steps "${SAVE_STEPS}" \\
    --max-train-rows "${MAX_TRAIN_ROWS}" \\
    --max-eval-rows "${MAX_EVAL_ROWS}" \\
    --seed "${SEED}" \\
    --device cuda \\
    --indexed-doc-bank

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 S63/S64 infra smoke done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
