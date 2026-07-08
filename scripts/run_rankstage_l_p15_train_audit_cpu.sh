#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-qwen4_train_depth100_local20_p15_manifest_$(date -u +%Y%m%dT%H%M%SZ)}
MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-p15-train-audit-v1}
RUN_ROOT="${OUTPUT_ROOT}/${RUN_NAME}"
IMAGE=${IMAGE:-q1-pplx-embed:st}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}
LOG_PATH=${LOG_PATH:-/home/huoju/leask/logs/rankstage_l_p15_train_audit_${RUN_NAME}.log}
ENABLE_SELF_LOG=${ENABLE_SELF_LOG:-1}

if [[ "$ENABLE_SELF_LOG" == "1" && "${RANKSTAGE_L_SELF_LOG:-0}" != "1" ]]; then
  mkdir -p "$(dirname "$LOG_PATH")"
  export RANKSTAGE_L_SELF_LOG=1
  exec > >(tee -a "$LOG_PATH") 2>&1
fi

SCORE_PATH=${SCORE_PATH:-/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_teacher_scores_Qwen3-Reranker-4B-fixedtok/Qwen3-Reranker-4B-fixedtok_top100_train_qall_smoke.scores.jsonl}
TRAIN_SLATE=${TRAIN_SLATE:-/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_depth100_Qwen3-Reranker-4B-fixedtok/rankstage_l_slate_train_q0_Qwen3-Reranker-4B-fixedtok_depth100.jsonl}
SURFACES=${SURFACES:-"mix_dev_fullold qa_heldout"}
PRIOR=${PRIOR:-negative_log_rank}
ALPHA=${ALPHA:-0.5}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-0}
WEIGHTED_SLATE_SIZE=${WEIGHTED_SLATE_SIZE:-512}
SEED=${SEED:-42}
SLICE_MODE=${SLICE_MODE:-p15}
MAX_REPLACEMENT_PER_QUERY=${MAX_REPLACEMENT_PER_QUERY:-0}
ACCEPTED_GATE=${ACCEPTED_GATE:-dense_mean_top20>=2.31069 OR score_top5_original_rank_mean>=18.4}
LABEL=${LABEL:-train_depth100_top50safe_${SLICE_MODE}_q${WEIGHTED_SLATE_SIZE}}

CAL_ROOT="${RUN_ROOT}/calibrated"
EVAL_ROOT="${RUN_ROOT}/eval"
FEATURE_ROOT="${RUN_ROOT}/features"
MANIFEST_ROOT="${RUN_ROOT}/manifest"
mkdir -p "$CAL_ROOT/depth20" "$CAL_ROOT/depth100" "$EVAL_ROOT/depth20" "$EVAL_ROOT/depth100" "$FEATURE_ROOT" "$MANIFEST_ROOT"

surface_args=()
for surface in $SURFACES; do
  surface_args+=(--surface "$surface")
done

alpha_label=$(python3 - "$ALPHA" <<'PY'
import sys
print(f'{float(sys.argv[1]):g}'.replace('-', 'm').replace('.', 'p'))
PY
)

DEPTH20_PREFIX="${RUN_NAME}_train_top100_depth20"
DEPTH100_PREFIX="${RUN_NAME}_train_top100_depth100"
DEPTH20_LABEL="${DEPTH20_PREFIX}_${PRIOR}_a${alpha_label}"
DEPTH100_LABEL="${DEPTH100_PREFIX}_${PRIOR}_a${alpha_label}"
DEPTH20_SCORE="${CAL_ROOT}/depth20/${DEPTH20_LABEL}.scores.jsonl"
DEPTH100_SCORE="${CAL_ROOT}/depth100/${DEPTH100_LABEL}.scores.jsonl"
DEPTH20_PER_QUERY="${EVAL_ROOT}/depth20/${DEPTH20_LABEL}_per_query.csv"
DEPTH100_PER_QUERY="${EVAL_ROOT}/depth100/${DEPTH100_LABEL}_per_query.csv"
BASELINE_PER_QUERY="${EVAL_ROOT}/depth100/${DEPTH100_LABEL}_baseline_per_query.csv"
FEATURES_PATH="${FEATURE_ROOT}/${RUN_NAME}_depth100_vs_local20_depth_gate_features.csv"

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
echo "[run_root] ${RUN_ROOT}"
echo "[log_path] ${LOG_PATH}"
echo "[score_path] ${SCORE_PATH}"
echo "[train_slate] ${TRAIN_SLATE}"
echo "[accepted_gate] ${ACCEPTED_GATE}"
echo "[weighted_slate_size] ${WEIGHTED_SLATE_SIZE}"
echo "[slice_mode] ${SLICE_MODE}"
echo "[max_replacement_per_query] ${MAX_REPLACEMENT_PER_QUERY}"

echo "[calibrate:depth20] $(date -Is)"
run_cpu_python scripts/calibrate_rankstage_l_scores.py \
  --candidate-scores "$SCORE_PATH" \
  --output-root "${CAL_ROOT}/depth20" \
  --label-prefix "$DEPTH20_PREFIX" \
  --prior "$PRIOR" \
  --alpha "$ALPHA" \
  --depth 20

echo "[calibrate:depth100] $(date -Is)"
run_cpu_python scripts/calibrate_rankstage_l_scores.py \
  --candidate-scores "$SCORE_PATH" \
  --output-root "${CAL_ROOT}/depth100" \
  --label-prefix "$DEPTH100_PREFIX" \
  --prior "$PRIOR" \
  --alpha "$ALPHA" \
  --depth 100

echo "[eval:depth20] $(date -Is)"
run_cpu_python scripts/eval_rankstage_l.py \
  --manifest "$MANIFEST" \
  --output-root "${EVAL_ROOT}/depth20" \
  --candidate-scores "$DEPTH20_SCORE" \
  --candidate-label "$DEPTH20_LABEL" \
  --split train \
  "${surface_args[@]}" \
  --rerank-depth 20 \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"

echo "[eval:depth100] $(date -Is)"
run_cpu_python scripts/eval_rankstage_l.py \
  --manifest "$MANIFEST" \
  --output-root "${EVAL_ROOT}/depth100" \
  --candidate-scores "$DEPTH100_SCORE" \
  --candidate-label "$DEPTH100_LABEL" \
  --split train \
  "${surface_args[@]}" \
  --rerank-depth 100 \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"

echo "[diagnose:depth100-vs-local20] $(date -Is)"
run_cpu_python scripts/diagnose_rankstage_l_depth_gate.py \
  --manifest "$MANIFEST" \
  --candidate-scores "$DEPTH100_SCORE" \
  --depth-per-query "$DEPTH100_PER_QUERY" \
  --fallback-per-query "$DEPTH20_PER_QUERY" \
  --baseline-per-query "$BASELINE_PER_QUERY" \
  --output-root "$FEATURE_ROOT" \
  --label "${RUN_NAME}_depth100_vs_local20" \
  "${surface_args[@]}" \
  --rerank-depth 100 \
  --fallback-label local20 \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES"

echo "[p15-manifest] $(date -Is)"
run_cpu_python scripts/build_rankstage_l_p15_slice_manifest.py \
  --features "$FEATURES_PATH" \
  --depth-per-query "$DEPTH100_PER_QUERY" \
  --fallback-per-query "$DEPTH20_PER_QUERY" \
  --baseline-per-query "$BASELINE_PER_QUERY" \
  --train-slate "$TRAIN_SLATE" \
  --output-root "$MANIFEST_ROOT" \
  --label "$LABEL" \
  --accepted-gate "$ACCEPTED_GATE" \
  --slice-mode "$SLICE_MODE" \
  --weighted-slate-size "$WEIGHTED_SLATE_SIZE" \
  --max-replacement-per-query "$MAX_REPLACEMENT_PER_QUERY" \
  --seed "$SEED"

cat > "${RUN_ROOT}/p15_train_audit_outputs.json" <<JSON
{
  "run_name": "${RUN_NAME}",
  "run_root": "${RUN_ROOT}",
  "depth20_score": "${DEPTH20_SCORE}",
  "depth100_score": "${DEPTH100_SCORE}",
  "depth20_per_query": "${DEPTH20_PER_QUERY}",
  "depth100_per_query": "${DEPTH100_PER_QUERY}",
  "baseline_per_query": "${BASELINE_PER_QUERY}",
  "features": "${FEATURES_PATH}",
  "slice_mode": "${SLICE_MODE}",
  "accepted_gate": "${ACCEPTED_GATE}",
  "weighted_slate_size": ${WEIGHTED_SLATE_SIZE},
  "max_replacement_per_query": ${MAX_REPLACEMENT_PER_QUERY},
  "manifest_summary": "${MANIFEST_ROOT}/${LABEL}_slice_manifest_summary.json",
  "manifest_report": "${MANIFEST_ROOT}/${LABEL}_slice_manifest_report.md",
  "weighted_slate": "${MANIFEST_ROOT}/${LABEL}_weighted_slate.jsonl"
}
JSON

echo "[outputs] ${RUN_ROOT}/p15_train_audit_outputs.json"
echo "[done] $(date -Is)"
