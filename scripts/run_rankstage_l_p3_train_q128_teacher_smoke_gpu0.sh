#!/usr/bin/env bash
set -euo pipefail

TEACHER_LABEL=${TEACHER_LABEL:?set TEACHER_LABEL}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH}
BACKEND=${BACKEND:-causal_yes_no}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_LENGTH=${MAX_LENGTH:-512}
TOP_K=${TOP_K:-100}
MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-128}
TORCH_DTYPE=${TORCH_DTYPE:-float16}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
PAD_TO_MULTIPLE_OF=${PAD_TO_MULTIPLE_OF:-8}
FLUSH_EVERY=${FLUSH_EVERY:-1}
RESUME=${RESUME:-1}
if [[ "$MAX_QUERIES_PER_SURFACE" -gt 0 ]]; then
  SUBSET=q${MAX_QUERIES_PER_SURFACE}
else
  SUBSET=qall
fi

SCORER_EXTRA_ARGS=()
if [[ "$RESUME" == "1" || "$RESUME" == "true" || "$RESUME" == "yes" ]]; then
  SCORER_EXTRA_ARGS+=(--resume)
fi

SAFE_LABEL=${TEACHER_LABEL//\//_}
SCORE_OUT=/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_${SUBSET}_teacher_scores_${SAFE_LABEL}
SLATE_OUT=/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_${SUBSET}_depth${TOP_K}_${SAFE_LABEL}
TOOLS_ROOT=/home/huoju/leask/runs/rankstage-l-tools-v1
MANIFEST=/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json
SCORES=${SCORE_OUT}/${SAFE_LABEL}_top${TOP_K}_train_${SUBSET}_smoke.scores.jsonl

echo "[start] $(date -Is)"
echo "[teacher] ${TEACHER_LABEL}"
echo "[gpu before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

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
    --model-id "$TEACHER_LABEL" \
    --model-path "$MODEL_PATH" \
    --split train \
    --top-k "$TOP_K" \
    --max-queries-per-surface "$MAX_QUERIES_PER_SURFACE" \
    --batch-size "$BATCH_SIZE" \
    --max-length "$MAX_LENGTH" \
    --backend "$BACKEND" \
    --device cuda \
    --torch-dtype "$TORCH_DTYPE" \
    --attn-implementation "$ATTN_IMPLEMENTATION" \
    --pad-to-multiple-of "$PAD_TO_MULTIPLE_OF" \
    --flush-every "$FLUSH_EVERY" \
    "${SCORER_EXTRA_ARGS[@]}"

docker run --rm \
  -v /home/huoju/leask:/home/huoju/leask \
  -v /data/public/models:/data/public/models \
  -v /data/public/models/huggingface:/data/public/models/huggingface \
  -w "$TOOLS_ROOT" \
  q1-pplx-embed:st \
  python scripts/build_rankstage_l_slate_dataset.py \
    --manifest "$MANIFEST" \
    --teacher-scores "$SCORES" \
    --teacher-label "$TEACHER_LABEL" \
    --split train \
    --slate-depth "$TOP_K" \
    --primary-teacher-depth "$TOP_K" \
    --diagnostic-teacher-depth "$TOP_K" \
    --max-queries-per-surface "$MAX_QUERIES_PER_SURFACE" \
    --output-root "$SLATE_OUT" \
    --output-prefix "rankstage_l_slate_train_q${MAX_QUERIES_PER_SURFACE}_${SAFE_LABEL}_depth${TOP_K}"

echo "[gpu after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[done] $(date -Is)"
