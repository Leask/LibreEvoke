#!/usr/bin/env bash
set -euo pipefail

echo "[start] $(date -Is)"
echo "[gpu before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

SCORE_OUT=/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_q128_teacher_scores
SLATE_OUT=/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_q128_depth100_qwen8
TOOLS_ROOT=/home/huoju/leask/runs/rankstage-l-tools-v1
MANIFEST=/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json
MODEL=/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-8B/snapshots/77d193c791ed757ca307ee72715aa132723da912
SCORES=${SCORE_OUT}/Qwen3-Reranker-8B-fixedtok_top100_train_q128_smoke.scores.jsonl

mkdir -p "$SCORE_OUT" "$SLATE_OUT"

docker run --rm --gpus device=0 --ipc=host \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e HF_HOME=/data/public/models/huggingface \
  -e HF_HUB_CACHE=/data/public/models/huggingface/hub \
  -e TRANSFORMERS_OFFLINE=1 \
  -e HF_DATASETS_OFFLINE=1 \
  -v /home/huoju/leask:/home/huoju/leask \
  -v /data/public/models:/data/public/models \
  -v /data/public/models/huggingface:/data/public/models/huggingface \
  -w "$TOOLS_ROOT" \
  q1-pplx-embed:st \
  python scripts/score_rankstage_l_teacher.py \
    --manifest "$MANIFEST" \
    --output-root "$SCORE_OUT" \
    --model-id Qwen3-Reranker-8B-fixedtok \
    --model-path "$MODEL" \
    --split train \
    --top-k 100 \
    --max-queries-per-surface 128 \
    --batch-size 2 \
    --max-length 512 \
    --backend causal_yes_no \
    --device cuda

docker run --rm \
  -v /home/huoju/leask:/home/huoju/leask \
  -v /data/public/models:/data/public/models \
  -v /data/public/models/huggingface:/data/public/models/huggingface \
  -w "$TOOLS_ROOT" \
  q1-pplx-embed:st \
  python scripts/build_rankstage_l_slate_dataset.py \
    --manifest "$MANIFEST" \
    --teacher-scores "$SCORES" \
    --teacher-label Qwen3-Reranker-8B-fixedtok \
    --split train \
    --slate-depth 100 \
    --primary-teacher-depth 100 \
    --diagnostic-teacher-depth 100 \
    --max-queries-per-surface 128 \
    --output-root "$SLATE_OUT" \
    --output-prefix rankstage_l_slate_train_q128_qwen8_depth100

echo "[gpu after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[done] $(date -Is)"
