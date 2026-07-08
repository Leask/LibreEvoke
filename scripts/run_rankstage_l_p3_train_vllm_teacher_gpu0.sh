#!/usr/bin/env bash
set -euo pipefail

TEACHER_LABEL=${TEACHER_LABEL:?set TEACHER_LABEL}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH}
BATCH_SIZE=${BATCH_SIZE:-100}
MAX_LENGTH=${MAX_LENGTH:-512}
TOP_K=${TOP_K:-100}
MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-128}
TORCH_DTYPE=${TORCH_DTYPE:-float16}
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.90}
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-0}
VLLM_LOGPROBS=${VLLM_LOGPROBS:-2}
VLLM_YES_NO_LOGIT_BIAS=${VLLM_YES_NO_LOGIT_BIAS:-100.0}
FLUSH_EVERY=${FLUSH_EVERY:-1}
RESUME=${RESUME:-1}
if [[ "$MAX_QUERIES_PER_SURFACE" -gt 0 ]]; then
  SUBSET=q${MAX_QUERIES_PER_SURFACE}
else
  SUBSET=qall
fi

SAFE_LABEL=${TEACHER_LABEL//\//_}
SCORE_OUT=/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_${SUBSET}_teacher_scores_${SAFE_LABEL}
SLATE_OUT=/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_${SUBSET}_depth${TOP_K}_${SAFE_LABEL}
TOOLS_ROOT=/home/huoju/leask/runs/rankstage-l-tools-v1
MANIFEST=/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json
SCORES=${SCORE_OUT}/${SAFE_LABEL}_top${TOP_K}_train_${SUBSET}_smoke.scores.jsonl

SCORER_EXTRA_ARGS=()
if [[ "$RESUME" == "1" || "$RESUME" == "true" || "$RESUME" == "yes" ]]; then
  SCORER_EXTRA_ARGS+=(--resume)
fi
if [[ "$VLLM_MAX_MODEL_LEN" -gt 0 ]]; then
  SCORER_EXTRA_ARGS+=(--vllm-max-model-len "$VLLM_MAX_MODEL_LEN")
fi

echo "[start] $(date -Is)"
echo "[teacher] ${TEACHER_LABEL}"
echo "[gpu before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "$SCORE_OUT" "$SLATE_OUT"

docker run --rm --gpus device=0 --ipc=host \
  --entrypoint /usr/bin/python3 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e HF_HOME=/data/public/models/huggingface \
  -e HF_HUB_CACHE=/data/public/models/huggingface/hub \
  -e TRANSFORMERS_OFFLINE=1 \
  -e HF_DATASETS_OFFLINE=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -v /home/huoju/leask:/home/huoju/leask \
  -v /data/public/models:/data/public/models \
  -v /data/public/models/huggingface:/data/public/models/huggingface \
  -w "$TOOLS_ROOT" \
  vllm/vllm-openai:latest \
  scripts/score_rankstage_l_teacher.py \
    --manifest "$MANIFEST" \
    --output-root "$SCORE_OUT" \
    --model-id "$TEACHER_LABEL" \
    --model-path "$MODEL_PATH" \
    --split train \
    --top-k "$TOP_K" \
    --max-queries-per-surface "$MAX_QUERIES_PER_SURFACE" \
    --batch-size "$BATCH_SIZE" \
    --max-length "$MAX_LENGTH" \
    --backend vllm_causal_yes_no \
    --device cuda \
    --torch-dtype "$TORCH_DTYPE" \
    --vllm-gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --vllm-logprobs "$VLLM_LOGPROBS" \
    --vllm-yes-no-logit-bias "$VLLM_YES_NO_LOGIT_BIAS" \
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
