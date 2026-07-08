#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-s17b_qwen4_depth50_last1_qps64_d50_$(date -u +%Y%m%dT%H%M%SZ)}
LOG_PATH=${LOG_PATH:-/home/huoju/leask/logs/rankstage_l2_s17b_${RUN_NAME}.log}
ENABLE_SELF_LOG=${ENABLE_SELF_LOG:-1}

if [[ "$ENABLE_SELF_LOG" == "1" && "${RANKSTAGE_L2_SELF_LOG:-0}" != "1" ]]; then
  mkdir -p "$(dirname "$LOG_PATH")"
  export RANKSTAGE_L2_SELF_LOG=1
  exec > >(tee -a "$LOG_PATH") 2>&1
fi

MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}

OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l2-s17-depth50-v1/${RUN_NAME}}
TEACHER_ROOT=${TEACHER_ROOT:-${OUTPUT_ROOT}/teacher_scores}
SLATE_ROOT=${SLATE_ROOT:-${OUTPUT_ROOT}/slate}
TRAIN_ROOT=${TRAIN_ROOT:-${OUTPUT_ROOT}/train}
EVAL_ROOT=${EVAL_ROOT:-${OUTPUT_ROOT}/eval}
SLATE_PREFIX=${SLATE_PREFIX:-rankstage_l2_s17b_qwen4_depth50_train}
SLATE_PATH="${SLATE_ROOT}/${SLATE_PREFIX}.jsonl"

QWEN4_TRAIN_DEPTH100_SCORE=${QWEN4_TRAIN_DEPTH100_SCORE:-/home/huoju/leask/runs/rankstage-l-p15b-train-audit-v1/qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z/calibrated/depth100/qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z_train_top100_depth100_negative_log_rank_a0p5.scores.jsonl}
QWEN4_TRAIN_DEPTH50_LABEL=${QWEN4_TRAIN_DEPTH50_LABEL:-qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z_train_top100_depth50_negative_log_rank_a0p5}
QWEN4_TRAIN_DEPTH50_SCORE=${QWEN4_TRAIN_DEPTH50_SCORE:-${TEACHER_ROOT}/${QWEN4_TRAIN_DEPTH50_LABEL}.scores.jsonl}

TRAIN_RUN_NAME=${TRAIN_RUN_NAME:-${RUN_NAME}_train}
EVAL_RUN_NAME=${EVAL_RUN_NAME:-${RUN_NAME}_eval}
MODEL_ID=${MODEL_ID:-${RUN_NAME}_checkpoint_depth50}

TOP_K=${TOP_K:-50}
RERANK_DEPTH=${RERANK_DEPTH:-50}
ALPHA=${ALPHA:-0.5}
PRIOR=${PRIOR:-negative_log_rank}
EVAL_SPLITS=${EVAL_SPLITS:-validation}
EVAL_MAX_QUERIES_PER_SURFACE=${EVAL_MAX_QUERIES_PER_SURFACE:-128}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-8}
EVAL_MAX_LENGTH=${EVAL_MAX_LENGTH:-512}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}

ALPHA_LABEL=$(python3 - "$ALPHA" <<'PY'
import sys
print(f'{float(sys.argv[1]):g}'.replace('-', 'm').replace('.', 'p'))
PY
)

run_cpu_python() {
  docker run --rm \
    --user "$DOCKER_USER" \
    -e CUDA_VISIBLE_DEVICES= \
    -e HF_HOME=/data/public/models/huggingface \
    -e HF_HUB_CACHE=/data/public/models/huggingface/hub \
    -e TRANSFORMERS_OFFLINE=1 \
    -e HF_DATASETS_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -v /home/huoju/leask:/home/huoju/leask \
    -v /data/public/models:/data/public/models \
    -v /data/public/models/huggingface:/data/public/models/huggingface \
    -w "$TOOLS_ROOT" \
    "$IMAGE" \
    python "$@"
}

run_gpu_python() {
  docker run --rm --gpus device=0 --ipc=host \
    --user "$DOCKER_USER" \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e HF_HOME=/data/public/models/huggingface \
    -e HF_HUB_CACHE=/data/public/models/huggingface/hub \
    -e TRANSFORMERS_OFFLINE=1 \
    -e HF_DATASETS_OFFLINE=1 \
    -e TOKENIZERS_PARALLELISM=false \
    -v /home/huoju/leask:/home/huoju/leask \
    -v /data/public/models:/data/public/models \
    -v /data/public/models/huggingface:/data/public/models/huggingface \
    -w "$TOOLS_ROOT" \
    "$IMAGE" \
    python "$@"
}

echo "[start] $(date -Is)"
echo "[run_name] ${RUN_NAME}"
echo "[output_root] ${OUTPUT_ROOT}"
echo "[log_path] ${LOG_PATH}"
echo "[gpu_policy] docker --gpus device=0, CUDA_VISIBLE_DEVICES=0 for train/eval scoring"
echo "[gpu0 before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "$TEACHER_ROOT" "$SLATE_ROOT" "$TRAIN_ROOT" "$EVAL_ROOT"

echo "[derive-train-depth50-teacher] $(date -Is)"
run_cpu_python scripts/derive_rankstage_l_calibrated_depth.py \
  --source-scores "$QWEN4_TRAIN_DEPTH100_SCORE" \
  --output-root "$TEACHER_ROOT" \
  --label "$QWEN4_TRAIN_DEPTH50_LABEL" \
  --source-prior negative_log_rank \
  --source-alpha 0.5 \
  --source-depth 100 \
  --target-prior negative_log_rank \
  --target-alpha 0.5 \
  --target-depth 50

echo "[build-slate] $(date -Is)"
run_cpu_python scripts/build_rankstage_l_slate_dataset.py \
  --manifest "$MANIFEST" \
  --teacher-scores "$QWEN4_TRAIN_DEPTH50_SCORE" \
  --teacher-label Qwen4-base-depth50-a0p5 \
  --output-root "$SLATE_ROOT" \
  --split train \
  --slate-depth 100 \
  --primary-teacher-depth 50 \
  --diagnostic-teacher-depth 50 \
  --output-prefix "$SLATE_PREFIX"

echo "[train] $(date -Is)"
env \
  TRAIN_SLATE="$SLATE_PATH" \
  OUTPUT_ROOT="$TRAIN_ROOT" \
  RUN_NAME="$TRAIN_RUN_NAME" \
  MAX_QUERIES_PER_SURFACE="${MAX_QUERIES_PER_SURFACE:-64}" \
  MAX_DOCS_PER_QUERY="${MAX_DOCS_PER_QUERY:-50}" \
  TEACHER_TOP_K="${TEACHER_TOP_K:-50}" \
  DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-1}" \
  MAX_LENGTH="${MAX_LENGTH:-384}" \
  EPOCHS="${EPOCHS:-1}" \
  GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}" \
  LEARNING_RATE="${LEARNING_RATE:-2e-7}" \
  TEACHER_KL_WEIGHT="${TEACHER_KL_WEIGHT:-1.0}" \
  TEACHER_PAIR_WEIGHT="${TEACHER_PAIR_WEIGHT:-0.5}" \
  QREL_PAIR_WEIGHT="${QREL_PAIR_WEIGHT:-1.5}" \
  GUARD_PAIR_WEIGHT="${GUARD_PAIR_WEIGHT:-8.0}" \
  B800_PRIOR_PAIR_WEIGHT="${B800_PRIOR_PAIR_WEIGHT:-0.05}" \
  PAIR_MARGIN="${PAIR_MARGIN:-0.15}" \
  TRAINABLE_MODE=last_n \
  TRAINABLE_LAST_N_LAYERS="${TRAINABLE_LAST_N_LAYERS:-1}" \
  TRAIN_LM_HEAD=0 \
  TORCH_DTYPE=bfloat16 \
  ATTN_IMPLEMENTATION=sdpa \
  LOG_EVERY="${LOG_EVERY:-5}" \
  GRADIENT_CHECKPOINTING=1 \
  COMPILE=0 \
  SKIP_CHECKPOINT_SAVE=0 \
  ADAMW_FUSED=1 \
  bash scripts/run_rankstage_l_p4_qwen4_last1_smoke_gpu0.sh

CHECKPOINT="${TRAIN_ROOT}/${TRAIN_RUN_NAME}/checkpoint-final"
echo "[checkpoint] ${CHECKPOINT}"

LOSS_AUDIT_ROOT="${EVAL_ROOT}/${EVAL_RUN_NAME}/top${TOP_K}_depth${RERANK_DEPTH}_${PRIOR}_a${ALPHA}/audit/loss"
LOSS_AUDIT_ARGS=()
for SPLIT in $EVAL_SPLITS; do
  SPLIT_ROOT="${EVAL_ROOT}/${EVAL_RUN_NAME}/top${TOP_K}_depth${RERANK_DEPTH}_${PRIOR}_a${ALPHA}/${SPLIT}"
  SCORE_ROOT="${SPLIT_ROOT}/score"
  CAL_ROOT="${SPLIT_ROOT}/calibrated"
  SPLIT_EVAL_ROOT="${SPLIT_ROOT}/eval"
  POLICY_AUDIT_ROOT="${SPLIT_ROOT}/policy_audit"
  SUBSET_LABEL="qall"
  if [[ "$EVAL_MAX_QUERIES_PER_SURFACE" -gt 0 ]]; then
    SUBSET_LABEL="q${EVAL_MAX_QUERIES_PER_SURFACE}"
  fi
  SCORE_LABEL="${MODEL_ID}_top${TOP_K}_${SPLIT}_${SUBSET_LABEL}_smoke"
  SCORE_PATH="${SCORE_ROOT}/${SCORE_LABEL}.scores.jsonl"
  LABEL_PREFIX="${EVAL_RUN_NAME}_${SPLIT}_top${TOP_K}_depth${RERANK_DEPTH}"
  CAL_LABEL="${LABEL_PREFIX}_${PRIOR}_a${ALPHA_LABEL}"
  CAL_SCORE_PATH="${CAL_ROOT}/${CAL_LABEL}.scores.jsonl"

  mkdir -p "$SCORE_ROOT" "$CAL_ROOT" "$SPLIT_EVAL_ROOT" "$POLICY_AUDIT_ROOT"

  echo "[score:${SPLIT}] $(date -Is)"
  run_gpu_python scripts/score_rankstage_l_teacher.py \
    --manifest "$MANIFEST" \
    --output-root "$SCORE_ROOT" \
    --model-id "$MODEL_ID" \
    --model-path "$CHECKPOINT" \
    --split "$SPLIT" \
    --top-k "$TOP_K" \
    --max-queries-per-surface "$EVAL_MAX_QUERIES_PER_SURFACE" \
    --batch-size "$EVAL_BATCH_SIZE" \
    --max-length "$EVAL_MAX_LENGTH" \
    --backend causal_yes_no \
    --device cuda \
    --torch-dtype bfloat16 \
    --attn-implementation sdpa \
    --pad-to-multiple-of 8 \
    --resume \
    --flush-every 1

  echo "[calibrate:${SPLIT}] $(date -Is)"
  run_cpu_python scripts/calibrate_rankstage_l_scores.py \
    --candidate-scores "$SCORE_PATH" \
    --output-root "$CAL_ROOT" \
    --label-prefix "$LABEL_PREFIX" \
    --prior "$PRIOR" \
    --alpha "$ALPHA" \
    --depth "$RERANK_DEPTH"

  echo "[eval:${SPLIT}] $(date -Is)"
  run_cpu_python scripts/eval_rankstage_l.py \
    --manifest "$MANIFEST" \
    --output-root "$SPLIT_EVAL_ROOT" \
    --candidate-scores "$CAL_SCORE_PATH" \
    --candidate-label "$CAL_LABEL" \
    --split "$SPLIT" \
    --rerank-depth "$RERANK_DEPTH" \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --bootstrap-seed "$BOOTSTRAP_SEED"

  echo "[policy-audit:${SPLIT}] $(date -Is)"
  run_cpu_python scripts/audit_rankstage_l_local20_policy.py \
    --manifest "$MANIFEST" \
    --candidate-scores "$CAL_SCORE_PATH" \
    --split "$SPLIT" \
    --expected-depth "$RERANK_DEPTH" \
    --output-root "$POLICY_AUDIT_ROOT" \
    --output-prefix "${EVAL_RUN_NAME}_${SPLIT}_top${TOP_K}_depth${RERANK_DEPTH}_policy" \
    --fail-on-policy-violation

  LOSS_AUDIT_ARGS+=(
    --run "$SPLIT"
    "${SPLIT_EVAL_ROOT}/${CAL_LABEL}_summary.json"
    "${SPLIT_EVAL_ROOT}/${CAL_LABEL}_per_query.csv"
    "${SPLIT_EVAL_ROOT}/${CAL_LABEL}_baseline_per_query.csv"
  )
done

echo "[loss-audit] $(date -Is)"
mkdir -p "$LOSS_AUDIT_ROOT"
run_cpu_python scripts/audit_rankstage_l_losses.py \
  "${LOSS_AUDIT_ARGS[@]}" \
  --output-root "$LOSS_AUDIT_ROOT" \
  --output-prefix "${EVAL_RUN_NAME}_top${TOP_K}_depth${RERANK_DEPTH}_${PRIOR}_a${ALPHA_LABEL}"

python3 - "$OUTPUT_ROOT" "$TRAIN_ROOT" "$TRAIN_RUN_NAME" "$EVAL_ROOT" "$EVAL_RUN_NAME" "$TOP_K" "$RERANK_DEPTH" "$PRIOR" "$ALPHA" "$ALPHA_LABEL" <<'PY'
import json
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
train_root = Path(sys.argv[2])
train_run = sys.argv[3]
eval_root = Path(sys.argv[4])
eval_run = sys.argv[5]
top_k = sys.argv[6]
depth = sys.argv[7]
prior = sys.argv[8]
alpha = sys.argv[9]
alpha_label = sys.argv[10]
eval_summary = (
    eval_root / eval_run / f'top{top_k}_depth{depth}_{prior}_a{alpha}' / 'validation'
    / 'eval' / f'{eval_run}_validation_top{top_k}_depth{depth}_{prior}_a{alpha_label}_summary.json'
)
train_summary = train_root / train_run / 'summary.json'
payload = {
    'train_summary': str(train_summary),
    'eval_summary': str(eval_summary),
    'checkpoint': str(train_root / train_run / 'checkpoint-final'),
}
if eval_summary.is_file():
    payload['eval'] = json.loads(eval_summary.read_text(encoding='utf-8'))
if train_summary.is_file():
    payload['train'] = json.loads(train_summary.read_text(encoding='utf-8'))
path = output_root / f'{train_run}_s17b_smoke_summary.json'
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps({'s17b_summary': str(path)}, ensure_ascii=False, sort_keys=True))
PY

echo "[gpu0 after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[done] $(date -Is)"
echo "[output_root] ${OUTPUT_ROOT}"
