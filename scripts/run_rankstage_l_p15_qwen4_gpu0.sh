#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-qwen4_p15slice_q512_last1_d12_e1_guard16_qrel4_b800p05_bf16_$(date -u +%Y%m%dT%H%M%SZ)}
LOG_PATH=${LOG_PATH:-/home/huoju/leask/logs/rankstage_l_p15_qwen4_train_${RUN_NAME}.log}
ENABLE_SELF_LOG=${ENABLE_SELF_LOG:-1}

if [[ "$ENABLE_SELF_LOG" == "1" && "${RANKSTAGE_L_SELF_LOG:-0}" != "1" ]]; then
  mkdir -p "$(dirname "$LOG_PATH")"
  export RANKSTAGE_L_SELF_LOG=1
  exec > >(tee -a "$LOG_PATH") 2>&1
fi

export TRAIN_SLATE=${TRAIN_SLATE:-/home/huoju/leask/runs/rankstage-l-p15-train-audit-v1/qwen4_train_depth100_local20_p15_manifest_20260705T211315Z/manifest/train_depth100_top50safe_p15_q512_weighted_slate.jsonl}
export OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-p15-targeted-train-v1}
export RUN_NAME

export MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-0}
export MAX_QUERIES=${MAX_QUERIES:-0}
export MAX_DOCS_PER_QUERY=${MAX_DOCS_PER_QUERY:-12}
export TEACHER_TOP_K=${TEACHER_TOP_K:-8}
export DOC_BATCH_SIZE=${DOC_BATCH_SIZE:-1}
export MAX_LENGTH=${MAX_LENGTH:-384}
export EPOCHS=${EPOCHS:-1}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-4}
export LEARNING_RATE=${LEARNING_RATE:-3e-7}
export TEACHER_KL_WEIGHT=${TEACHER_KL_WEIGHT:-0.2}
export TEACHER_PAIR_WEIGHT=${TEACHER_PAIR_WEIGHT:-0.1}
export QREL_PAIR_WEIGHT=${QREL_PAIR_WEIGHT:-4.0}
export GUARD_PAIR_WEIGHT=${GUARD_PAIR_WEIGHT:-16.0}
export B800_PRIOR_PAIR_WEIGHT=${B800_PRIOR_PAIR_WEIGHT:-0.05}
export PAIR_MARGIN=${PAIR_MARGIN:-0.25}
export TRAINABLE_MODE=${TRAINABLE_MODE:-last_n}
export TRAINABLE_LAST_N_LAYERS=${TRAINABLE_LAST_N_LAYERS:-1}
export TRAIN_LM_HEAD=${TRAIN_LM_HEAD:-0}
export TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
export ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
export LOG_EVERY=${LOG_EVERY:-5}
export GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-1}
export COMPILE=${COMPILE:-0}
export SKIP_CHECKPOINT_SAVE=${SKIP_CHECKPOINT_SAVE:-0}
export ADAMW_FUSED=${ADAMW_FUSED:-1}

echo "[p15-train-launch] $(date -Is)"
echo "[run_name] ${RUN_NAME}"
echo "[log_path] ${LOG_PATH}"
echo "[train_slate] ${TRAIN_SLATE}"
echo "[output_root] ${OUTPUT_ROOT}"
echo "[gpu_policy] docker --gpus device=0, CUDA_VISIBLE_DEVICES=0"

exec "$(dirname "$0")/run_rankstage_l_p4_qwen4_last1_smoke_gpu0.sh"
