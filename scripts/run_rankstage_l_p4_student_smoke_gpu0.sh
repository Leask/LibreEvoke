#!/usr/bin/env bash
set -euo pipefail

MODEL_ID=${MODEL_ID:-Qwen3-Reranker-0.6B-student-smoke}
MODEL_PATH=${MODEL_PATH:-/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-0.6B/snapshots/e61197ed45024b0ed8a2d74b80b4d909f1255473}
TRAIN_SLATE=${TRAIN_SLATE:-/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_depth100_Qwen3-Reranker-4B-fixedtok/rankstage_l_slate_train_q0_Qwen3-Reranker-4B-fixedtok_depth100.jsonl}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-p4-student-train-v1}
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
RUN_NAME=${RUN_NAME:-qwen06_last4_qps8_d12_e1_$(date -u +%Y%m%dT%H%M%SZ)}

MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-8}
MAX_QUERIES=${MAX_QUERIES:-0}
MAX_DOCS_PER_QUERY=${MAX_DOCS_PER_QUERY:-12}
TEACHER_TOP_K=${TEACHER_TOP_K:-6}
DOC_BATCH_SIZE=${DOC_BATCH_SIZE:-2}
MAX_LENGTH=${MAX_LENGTH:-512}
EPOCHS=${EPOCHS:-1}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-4}
LEARNING_RATE=${LEARNING_RATE:-1e-6}
TEACHER_KL_WEIGHT=${TEACHER_KL_WEIGHT:-0.7}
TEACHER_PAIR_WEIGHT=${TEACHER_PAIR_WEIGHT:-0.5}
QREL_PAIR_WEIGHT=${QREL_PAIR_WEIGHT:-1.0}
GUARD_PAIR_WEIGHT=${GUARD_PAIR_WEIGHT:-2.0}
B800_PRIOR_PAIR_WEIGHT=${B800_PRIOR_PAIR_WEIGHT:-0.0}
PAIR_MARGIN=${PAIR_MARGIN:-0.10}
TRAINABLE_MODE=${TRAINABLE_MODE:-last_n}
TRAINABLE_LAST_N_LAYERS=${TRAINABLE_LAST_N_LAYERS:-2}
TRAIN_LM_HEAD=${TRAIN_LM_HEAD:-0}
TORCH_DTYPE=${TORCH_DTYPE:-float32}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
LOG_EVERY=${LOG_EVERY:-2}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-0}
COMPILE=${COMPILE:-0}
SKIP_CHECKPOINT_SAVE=${SKIP_CHECKPOINT_SAVE:-0}
ADAMW_FUSED=${ADAMW_FUSED:-1}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}

EXTRA_ARGS=()
if [[ "$MAX_QUERIES" -gt 0 ]]; then
  EXTRA_ARGS+=(--max-queries "$MAX_QUERIES")
fi
if [[ "$GRADIENT_CHECKPOINTING" == "1" || "$GRADIENT_CHECKPOINTING" == "true" ]]; then
  EXTRA_ARGS+=(--gradient-checkpointing)
fi
if [[ "$COMPILE" == "1" || "$COMPILE" == "true" ]]; then
  EXTRA_ARGS+=(--compile)
fi
if [[ "$SKIP_CHECKPOINT_SAVE" == "1" || "$SKIP_CHECKPOINT_SAVE" == "true" ]]; then
  EXTRA_ARGS+=(--skip-checkpoint-save)
fi
if [[ "$ADAMW_FUSED" == "0" || "$ADAMW_FUSED" == "false" ]]; then
  EXTRA_ARGS+=(--no-adamw-fused)
fi
if [[ "$TRAIN_LM_HEAD" == "1" || "$TRAIN_LM_HEAD" == "true" ]]; then
  EXTRA_ARGS+=(--train-lm-head)
fi

echo "[start] $(date -Is)"
echo "[run] ${RUN_NAME}"
echo "[model] ${MODEL_ID}"
echo "[gpu before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "$OUTPUT_ROOT"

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
  q1-pplx-embed:st \
  python scripts/train_rankstage_l_student_smoke.py \
    --train-slate "$TRAIN_SLATE" \
    --output-root "$OUTPUT_ROOT" \
    --run-name "$RUN_NAME" \
    --model-id "$MODEL_ID" \
    --model-path "$MODEL_PATH" \
    --max-queries-per-surface "$MAX_QUERIES_PER_SURFACE" \
    --max-docs-per-query "$MAX_DOCS_PER_QUERY" \
    --teacher-top-k "$TEACHER_TOP_K" \
    --doc-batch-size "$DOC_BATCH_SIZE" \
    --max-length "$MAX_LENGTH" \
    --epochs "$EPOCHS" \
    --grad-accum-steps "$GRAD_ACCUM_STEPS" \
    --learning-rate "$LEARNING_RATE" \
    --teacher-kl-weight "$TEACHER_KL_WEIGHT" \
    --teacher-pair-weight "$TEACHER_PAIR_WEIGHT" \
    --qrel-pair-weight "$QREL_PAIR_WEIGHT" \
    --guard-pair-weight "$GUARD_PAIR_WEIGHT" \
    --b800-prior-pair-weight "$B800_PRIOR_PAIR_WEIGHT" \
    --pair-margin "$PAIR_MARGIN" \
    --trainable-mode "$TRAINABLE_MODE" \
    --trainable-last-n-layers "$TRAINABLE_LAST_N_LAYERS" \
    --torch-dtype "$TORCH_DTYPE" \
    --attn-implementation "$ATTN_IMPLEMENTATION" \
    --log-every "$LOG_EVERY" \
    "${EXTRA_ARGS[@]}"

echo "[gpu after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[done] $(date -Is)"
