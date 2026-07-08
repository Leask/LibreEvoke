#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-s16b_qwen4_local20_last1_qps64_d20_$(date -u +%Y%m%dT%H%M%SZ)}
LOG_PATH=${LOG_PATH:-/home/huoju/leask/logs/rankstage_l2_s16b_${RUN_NAME}.log}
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

OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l2-s16-local20-v1/${RUN_NAME}}
SLATE_ROOT=${SLATE_ROOT:-${OUTPUT_ROOT}/slate}
TRAIN_ROOT=${TRAIN_ROOT:-${OUTPUT_ROOT}/train}
EVAL_ROOT=${EVAL_ROOT:-${OUTPUT_ROOT}/eval}
SLATE_PREFIX=${SLATE_PREFIX:-rankstage_l2_s16b_qwen4_local20_train}
SLATE_PATH="${SLATE_ROOT}/${SLATE_PREFIX}.jsonl"

QWEN4_TRAIN_LOCAL20_SCORE=${QWEN4_TRAIN_LOCAL20_SCORE:-/home/huoju/leask/runs/rankstage-l-p15b-train-audit-v1/qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z/calibrated/depth20/qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z_train_top100_depth20_negative_log_rank_a0p5.scores.jsonl}

TRAIN_RUN_NAME=${TRAIN_RUN_NAME:-${RUN_NAME}_train}
EVAL_RUN_NAME=${EVAL_RUN_NAME:-${RUN_NAME}_eval}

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

echo "[start] $(date -Is)"
echo "[run_name] ${RUN_NAME}"
echo "[output_root] ${OUTPUT_ROOT}"
echo "[log_path] ${LOG_PATH}"
echo "[gpu_policy] docker --gpus device=0, CUDA_VISIBLE_DEVICES=0 for train/eval scoring"
echo "[gpu0 before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "$SLATE_ROOT" "$TRAIN_ROOT" "$EVAL_ROOT"

echo "[build-slate] $(date -Is)"
run_cpu_python scripts/build_rankstage_l_slate_dataset.py \
  --manifest "$MANIFEST" \
  --teacher-scores "$QWEN4_TRAIN_LOCAL20_SCORE" \
  --teacher-label Qwen4-base-local20-a0p5 \
  --output-root "$SLATE_ROOT" \
  --split train \
  --slate-depth 100 \
  --primary-teacher-depth 20 \
  --diagnostic-teacher-depth 20 \
  --output-prefix "$SLATE_PREFIX"

echo "[train] $(date -Is)"
env \
  TRAIN_SLATE="$SLATE_PATH" \
  OUTPUT_ROOT="$TRAIN_ROOT" \
  RUN_NAME="$TRAIN_RUN_NAME" \
  MAX_QUERIES_PER_SURFACE="${MAX_QUERIES_PER_SURFACE:-64}" \
  MAX_DOCS_PER_QUERY="${MAX_DOCS_PER_QUERY:-20}" \
  TEACHER_TOP_K="${TEACHER_TOP_K:-8}" \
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

echo "[eval-local20-validation-q128] $(date -Is)"
env \
  RUN_NAME="$EVAL_RUN_NAME" \
  MODEL_ID="${RUN_NAME}_checkpoint_local20" \
  MODEL_PATH="$CHECKPOINT" \
  OUTPUT_ROOT="$EVAL_ROOT" \
  SPLITS=validation \
  MAX_QUERIES_PER_SURFACE="${EVAL_MAX_QUERIES_PER_SURFACE:-128}" \
  TOP_K=20 \
  RERANK_DEPTH=20 \
  ALPHA=0.5 \
  PRIOR=negative_log_rank \
  BATCH_SIZE="${EVAL_BATCH_SIZE:-8}" \
  MAX_LENGTH=512 \
  TORCH_DTYPE=bfloat16 \
  ATTN_IMPLEMENTATION=sdpa \
  bash scripts/run_rankstage_l_p4_local20_gpu0.sh

python3 - "$OUTPUT_ROOT" "$TRAIN_ROOT" "$TRAIN_RUN_NAME" "$EVAL_ROOT" "$EVAL_RUN_NAME" <<'PY'
import json
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
train_root = Path(sys.argv[2])
train_run = sys.argv[3]
eval_root = Path(sys.argv[4])
eval_run = sys.argv[5]
eval_summary = (
    eval_root / eval_run / 'top20_local20_negative_log_rank_a0.5' / 'validation'
    / 'eval' / f'{eval_run}_validation_top20_local20_negative_log_rank_a0p5_summary.json'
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
path = output_root / f'{train_run}_s16b_smoke_summary.json'
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps({'s16b_summary': str(path)}, ensure_ascii=False, sort_keys=True))
PY

echo "[gpu0 after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[done] $(date -Is)"
echo "[output_root] ${OUTPUT_ROOT}"
