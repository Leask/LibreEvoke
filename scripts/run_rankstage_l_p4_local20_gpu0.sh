#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z}
MODEL_ID=${MODEL_ID:-${RUN_NAME}-local20-top20}
MODEL_PATH=${MODEL_PATH:-/home/huoju/leask/runs/rankstage-l-p4-student-train-v1/${RUN_NAME}/checkpoint-final}
MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1}
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}
SPLITS=${SPLITS:-"validation test"}
MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-0}

TOP_K=${TOP_K:-20}
RERANK_DEPTH=${RERANK_DEPTH:-20}
ALPHA=${ALPHA:-3.0}
PRIOR=${PRIOR:-negative_log_rank}
BATCH_SIZE=${BATCH_SIZE:-32}
MAX_LENGTH=${MAX_LENGTH:-512}
TORCH_DTYPE=${TORCH_DTYPE:-float16}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
PAD_TO_MULTIPLE_OF=${PAD_TO_MULTIPLE_OF:-8}
FLUSH_EVERY=${FLUSH_EVERY:-1}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}

RUN_ROOT="${OUTPUT_ROOT}/${RUN_NAME}/top20_local20_${PRIOR}_a${ALPHA}"
SPEC_PATH="${RUN_ROOT}/local20_candidate_spec.json"
LOSS_AUDIT_ROOT="${RUN_ROOT}/audit/loss"

ALPHA_LABEL=$(python3 - "$ALPHA" <<'PY'
import sys
print(f'{float(sys.argv[1]):g}'.replace('-', 'm').replace('.', 'p'))
PY
)

mkdir -p "$RUN_ROOT" "$LOSS_AUDIT_ROOT"

echo "[start] $(date -Is)"
echo "[run] ${RUN_NAME}"
echo "[model] ${MODEL_ID}"
echo "[checkpoint] ${MODEL_PATH}"
echo "[run_root] ${RUN_ROOT}"
echo "[gpu before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

python3 - "$SPEC_PATH" "$RUN_NAME" "$MODEL_ID" "$MODEL_PATH" "$MANIFEST" \
  "$RUN_ROOT" "$TOP_K" "$RERANK_DEPTH" "$PRIOR" "$ALPHA" "$TORCH_DTYPE" \
  "$ATTN_IMPLEMENTATION" "$SPLITS" <<'PY'
import datetime as dt
import json
import sys

(
    spec_path,
    run_name,
    model_id,
    model_path,
    manifest,
    run_root,
    top_k,
    rerank_depth,
    prior,
    alpha,
    torch_dtype,
    attn_implementation,
    splits,
) = sys.argv[1:]
payload = {
    "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    "candidate": "rankstage_l_student_local20",
    "run_name": run_name,
    "model_id": model_id,
    "model_path": model_path,
    "manifest": manifest,
    "run_root": run_root,
    "policy": {
        "score_original_top_k": int(top_k),
        "calibration_prior": prior,
        "calibration_alpha": float(alpha),
        "calibration_depth": int(rerank_depth),
        "eval_rerank_depth": int(rerank_depth),
        "membership_guarantee": "Only original B800 top20 receives non-baseline scores; ranks >20 keep B800 order.",
    },
    "runtime": {
        "gpu": "gpu0 only",
        "docker": True,
        "torch_dtype": torch_dtype,
        "attn_implementation": attn_implementation,
        "splits": splits.split(),
    },
}
with open(spec_path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
PY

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

LOSS_AUDIT_ARGS=()

for SPLIT in $SPLITS; do
  SPLIT_ROOT="${RUN_ROOT}/${SPLIT}"
  SCORE_ROOT="${SPLIT_ROOT}/score"
  CAL_ROOT="${SPLIT_ROOT}/calibrated"
  EVAL_ROOT="${SPLIT_ROOT}/eval"
  POLICY_AUDIT_ROOT="${SPLIT_ROOT}/policy_audit"
  SUBSET_LABEL="qall"
  if [[ "$MAX_QUERIES_PER_SURFACE" -gt 0 ]]; then
    SUBSET_LABEL="q${MAX_QUERIES_PER_SURFACE}"
  fi
  SCORE_LABEL="${MODEL_ID}_top${TOP_K}_${SPLIT}_${SUBSET_LABEL}_smoke"
  SCORE_PATH="${SCORE_ROOT}/${SCORE_LABEL}.scores.jsonl"
  LABEL_PREFIX="${RUN_NAME}_${SPLIT}_top${TOP_K}_local20"
  CAL_LABEL="${LABEL_PREFIX}_${PRIOR}_a${ALPHA_LABEL}"
  CAL_SCORE_PATH="${CAL_ROOT}/${CAL_LABEL}.scores.jsonl"

  mkdir -p "$SCORE_ROOT" "$CAL_ROOT" "$EVAL_ROOT" "$POLICY_AUDIT_ROOT"

  echo "[score:${SPLIT}] $(date -Is)"
  run_gpu_python scripts/score_rankstage_l_teacher.py \
    --manifest "$MANIFEST" \
    --output-root "$SCORE_ROOT" \
    --model-id "$MODEL_ID" \
    --model-path "$MODEL_PATH" \
    --split "$SPLIT" \
    --top-k "$TOP_K" \
    --max-queries-per-surface "$MAX_QUERIES_PER_SURFACE" \
    --batch-size "$BATCH_SIZE" \
    --max-length "$MAX_LENGTH" \
    --backend causal_yes_no \
    --device cuda \
    --torch-dtype "$TORCH_DTYPE" \
    --attn-implementation "$ATTN_IMPLEMENTATION" \
    --pad-to-multiple-of "$PAD_TO_MULTIPLE_OF" \
    --resume \
    --flush-every "$FLUSH_EVERY"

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
    --output-root "$EVAL_ROOT" \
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
    --output-prefix "${RUN_NAME}_${SPLIT}_top${TOP_K}_local20_policy" \
    --fail-on-policy-violation

  LOSS_AUDIT_ARGS+=(
    --run "$SPLIT"
    "${EVAL_ROOT}/${CAL_LABEL}_summary.json"
    "${EVAL_ROOT}/${CAL_LABEL}_per_query.csv"
    "${EVAL_ROOT}/${CAL_LABEL}_baseline_per_query.csv"
  )
done

echo "[loss-audit] $(date -Is)"
run_cpu_python scripts/audit_rankstage_l_losses.py \
  "${LOSS_AUDIT_ARGS[@]}" \
  --output-root "$LOSS_AUDIT_ROOT" \
  --output-prefix "${RUN_NAME}_top${TOP_K}_local20_${PRIOR}_a${ALPHA_LABEL}"

echo "[gpu after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[done] $(date -Is)"
echo "[spec] ${SPEC_PATH}"
echo "[run_root] ${RUN_ROOT}"
echo "[loss_audit] ${LOSS_AUDIT_ROOT}/${RUN_NAME}_top${TOP_K}_local20_${PRIOR}_a${ALPHA_LABEL}_summary.json"
