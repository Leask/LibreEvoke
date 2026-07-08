#!/usr/bin/env bash
set -euo pipefail

export MODEL_ID=${MODEL_ID:-Qwen3-Reranker-4B-student-last1-smoke}
export MODEL_PATH=${MODEL_PATH:-/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5}
export TRAIN_SLATE=${TRAIN_SLATE:-/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_depth100_Qwen3-Reranker-4B-fixedtok/rankstage_l_slate_train_q0_Qwen3-Reranker-4B-fixedtok_depth100.jsonl}
export OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-p4-student-train-v1}
export RUN_NAME=${RUN_NAME:-qwen4_last1_qps4_d12_e1_guard12_qrel3_b800p05_bf16_$(date -u +%Y%m%dT%H%M%SZ)}

export MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-4}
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
export QREL_PAIR_WEIGHT=${QREL_PAIR_WEIGHT:-3.0}
export GUARD_PAIR_WEIGHT=${GUARD_PAIR_WEIGHT:-12.0}
export B800_PRIOR_PAIR_WEIGHT=${B800_PRIOR_PAIR_WEIGHT:-0.05}
export PAIR_MARGIN=${PAIR_MARGIN:-0.25}
export TRAINABLE_MODE=${TRAINABLE_MODE:-last_n}
export TRAINABLE_LAST_N_LAYERS=${TRAINABLE_LAST_N_LAYERS:-1}
export TRAIN_LM_HEAD=${TRAIN_LM_HEAD:-0}
export TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
export ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
export LOG_EVERY=${LOG_EVERY:-1}
export GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-1}
export COMPILE=${COMPILE:-0}
export SKIP_CHECKPOINT_SAVE=${SKIP_CHECKPOINT_SAVE:-1}
export ADAMW_FUSED=${ADAMW_FUSED:-1}

exec "$(dirname "$0")/run_rankstage_l_p4_student_smoke_gpu0.sh"
