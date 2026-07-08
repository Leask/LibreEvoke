#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-qwen4_base_a0p5_q1_ood_$(date -u +%Y%m%dT%H%M%SZ)}
MODEL_ID=${MODEL_ID:-qwen4_base_nofinetune_q1_ood_local20}
MODEL_PATH=${MODEL_PATH:-/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-ood-q1-v1}
RUN_ROOT="${OUTPUT_ROOT}/${RUN_NAME}"
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}

Q1_TEXT_ROOT=${Q1_TEXT_ROOT:-/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean/q1_heldout_text_candidate_root}
Q1_PPLX_ROOT=${Q1_PPLX_ROOT:-/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_heldout_pplx_candidate_root_h160_clean}
Q1_TEXT_GATE_DEV_ROOT=${Q1_TEXT_GATE_DEV_ROOT:-/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean/q1_gate_dev_text_candidate_root}
Q1_PPLX_GATE_DEV_ROOT=${Q1_PPLX_GATE_DEV_ROOT:-/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_gate_dev_pplx_candidate_root_h160_clean}
SURFACES=${SURFACES:-"q1_text_heldout q1_pplx_heldout"}
UNIQUE_ROOT="${RUN_ROOT}/unique_query_roots"
Q1_TEXT_EVAL_ROOT="${UNIQUE_ROOT}/q1_text_heldout"
Q1_PPLX_EVAL_ROOT="${UNIQUE_ROOT}/q1_pplx_heldout"
Q1_TEXT_GATE_DEV_EVAL_ROOT="${UNIQUE_ROOT}/q1_text_gate_dev"
Q1_PPLX_GATE_DEV_EVAL_ROOT="${UNIQUE_ROOT}/q1_pplx_gate_dev"

MANIFEST_ROOT="${RUN_ROOT}/manifest"
MANIFEST_NAME=${MANIFEST_NAME:-rankstage_l_q1_ood_manifest.json}
MANIFEST="${MANIFEST_ROOT}/${MANIFEST_NAME}"
SCORE_ROOT="${RUN_ROOT}/score"
CAL_ROOT="${RUN_ROOT}/calibrated"
EVAL_ROOT="${RUN_ROOT}/eval_score_rows"
CASCADE_ROOT="${RUN_ROOT}/serving_fallback"
POLICY_AUDIT_ROOT="${RUN_ROOT}/policy_audit"
SUMMARY_PATH="${RUN_ROOT}/q1_ood_summary.json"
REPORT_PATH="${RUN_ROOT}/q1_ood_report.md"

SPLIT=${SPLIT:-all}
TOP_K=${TOP_K:-20}
RERANK_DEPTH=${RERANK_DEPTH:-20}
EXPECTED_SCORE_DEPTH=${EXPECTED_SCORE_DEPTH:-20}
MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-512}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_LENGTH=${MAX_LENGTH:-512}
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
PAD_TO_MULTIPLE_OF=${PAD_TO_MULTIPLE_OF:-8}
PRIOR=${PRIOR:-negative_log_rank}
ALPHA=${ALPHA:-0.5}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}

ALPHA_LABEL=$(python3 - "$ALPHA" <<'PY'
import sys
print(f'{float(sys.argv[1]):g}'.replace('-', 'm').replace('.', 'p'))
PY
)

SUBSET_LABEL="qall"
if [[ "$MAX_QUERIES_PER_SURFACE" -gt 0 ]]; then
  SUBSET_LABEL="q${MAX_QUERIES_PER_SURFACE}"
fi

SCORE_LABEL="${MODEL_ID}_top${TOP_K}_${SPLIT}_${SUBSET_LABEL}_smoke"
SCORE_PATH="${SCORE_ROOT}/${SCORE_LABEL}.scores.jsonl"
SCORE_SUMMARY="${SCORE_ROOT}/${SCORE_LABEL}.summary.json"
LABEL_PREFIX="${RUN_NAME}_${SPLIT}_top${TOP_K}_local20"
CAL_LABEL="${LABEL_PREFIX}_${PRIOR}_a${ALPHA_LABEL}"
CAL_SCORE_PATH="${CAL_ROOT}/${CAL_LABEL}.scores.jsonl"
EVAL_SUMMARY="${EVAL_ROOT}/${CAL_LABEL}_summary.json"
CASCADE_LABEL="${RUN_NAME}_${SPLIT}_top${TOP_K}_local20_${PRIOR}_a${ALPHA_LABEL}_serving_fallback"
CASCADE_SUMMARY="${CASCADE_ROOT}/${CASCADE_LABEL}_summary.json"

mkdir -p "$RUN_ROOT" "$MANIFEST_ROOT" "$SCORE_ROOT" "$CAL_ROOT" "$EVAL_ROOT" "$CASCADE_ROOT" "$POLICY_AUDIT_ROOT"

surface_root_args=()
surface_args=()
for surface in $SURFACES; do
  surface_args+=(--surface "$surface")
  case "$surface" in
    q1_text_heldout)
      surface_root_args+=(--surface-root "${surface}=${Q1_TEXT_EVAL_ROOT}")
      ;;
    q1_pplx_heldout)
      surface_root_args+=(--surface-root "${surface}=${Q1_PPLX_EVAL_ROOT}")
      ;;
    q1_text_gate_dev)
      surface_root_args+=(--surface-root "${surface}=${Q1_TEXT_GATE_DEV_EVAL_ROOT}")
      ;;
    q1_pplx_gate_dev)
      surface_root_args+=(--surface-root "${surface}=${Q1_PPLX_GATE_DEV_EVAL_ROOT}")
      ;;
    *)
      echo "unsupported OOD surface: ${surface}" >&2
      exit 2
      ;;
  esac
done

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

echo "[start] $(date -Is)"
echo "[run_name] ${RUN_NAME}"
echo "[surfaces] ${SURFACES}"
echo "[sample] max_queries_per_surface=${MAX_QUERIES_PER_SURFACE}"
echo "[run_root] ${RUN_ROOT}"
echo "[gpu before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

for surface in $SURFACES; do
  case "$surface" in
    q1_text_heldout)
      INPUT_ROOT="$Q1_TEXT_ROOT"
      EVAL_ROOT_UNIQUE="$Q1_TEXT_EVAL_ROOT"
      ;;
    q1_pplx_heldout)
      INPUT_ROOT="$Q1_PPLX_ROOT"
      EVAL_ROOT_UNIQUE="$Q1_PPLX_EVAL_ROOT"
      ;;
    q1_text_gate_dev)
      INPUT_ROOT="$Q1_TEXT_GATE_DEV_ROOT"
      EVAL_ROOT_UNIQUE="$Q1_TEXT_GATE_DEV_EVAL_ROOT"
      ;;
    q1_pplx_gate_dev)
      INPUT_ROOT="$Q1_PPLX_GATE_DEV_ROOT"
      EVAL_ROOT_UNIQUE="$Q1_PPLX_GATE_DEV_EVAL_ROOT"
      ;;
  esac
  echo "[unique-query-root:${surface}] $(date -Is)"
  run_cpu_python scripts/materialize_rankstage_l_unique_query_root.py \
    --input-root "$INPUT_ROOT" \
    --output-root "$EVAL_ROOT_UNIQUE" \
    --label "${RUN_NAME}_${surface}_unique_query"
done

echo "[manifest] $(date -Is)"
run_cpu_python scripts/build_rankstage_l_manifest.py \
  --output-root "$MANIFEST_ROOT" \
  --manifest-name "$MANIFEST_NAME" \
  "${surface_root_args[@]}"

echo "[score:${SPLIT}] $(date -Is)"
run_gpu_python scripts/score_rankstage_l_teacher.py \
  --manifest "$MANIFEST" \
  --output-root "$SCORE_ROOT" \
  --model-id "$MODEL_ID" \
  --model-path "$MODEL_PATH" \
  --split "$SPLIT" \
  "${surface_args[@]}" \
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
  --flush-every 1

echo "[calibrate:${SPLIT}] $(date -Is)"
run_cpu_python scripts/calibrate_rankstage_l_scores.py \
  --candidate-scores "$SCORE_PATH" \
  --output-root "$CAL_ROOT" \
  --label-prefix "$LABEL_PREFIX" \
  --prior "$PRIOR" \
  --alpha "$ALPHA" \
  --depth "$RERANK_DEPTH"

echo "[eval-score-rows:${SPLIT}] $(date -Is)"
run_cpu_python scripts/eval_rankstage_l.py \
  --manifest "$MANIFEST" \
  --output-root "$EVAL_ROOT" \
  --candidate-scores "$CAL_SCORE_PATH" \
  --candidate-label "$CAL_LABEL" \
  --split "$SPLIT" \
  "${surface_args[@]}" \
  --rerank-depth "$RERANK_DEPTH" \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
  --bootstrap-seed "$BOOTSTRAP_SEED"

echo "[policy-audit:${SPLIT}] $(date -Is)"
run_cpu_python scripts/audit_rankstage_l_local20_policy.py \
  --manifest "$MANIFEST" \
  --candidate-scores "$CAL_SCORE_PATH" \
  --split "$SPLIT" \
  "${surface_args[@]}" \
  --expected-depth "$EXPECTED_SCORE_DEPTH" \
  --output-root "$POLICY_AUDIT_ROOT" \
  --output-prefix "${RUN_NAME}_${SPLIT}_top${TOP_K}_local20_policy" \
  --fail-on-policy-violation

echo "[serving-fallback:${SPLIT}] $(date -Is)"
run_cpu_python scripts/apply_rankstage_l_local20_cascade.py \
  --manifest "$MANIFEST" \
  --candidate-scores "$CAL_SCORE_PATH" \
  --output-root "$CASCADE_ROOT" \
  --label "$CASCADE_LABEL" \
  --split "$SPLIT" \
  "${surface_args[@]}" \
  --rerank-depth "$RERANK_DEPTH" \
  --expected-score-depth "$EXPECTED_SCORE_DEPTH" \
  --missing-score-action b800 \
  --policy-violation-action fail \
  --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
  --bootstrap-seed "$BOOTSTRAP_SEED"

echo "[summarize] $(date -Is)"
run_cpu_python -c '
import json
import sys
from pathlib import Path

score_path = Path(sys.argv[1])
eval_path = Path(sys.argv[2])
cascade_path = Path(sys.argv[3])
summary_path = Path(sys.argv[4])
report_path = Path(sys.argv[5])
run_name = sys.argv[6]

score = json.loads(score_path.read_text(encoding="utf-8"))
evaluation = json.loads(eval_path.read_text(encoding="utf-8"))
cascade = json.loads(cascade_path.read_text(encoding="utf-8"))
timing = score.get("diagnostics", {}).get("timing", {})
coverage = score.get("diagnostics", {})
deltas = evaluation.get("deltas", {})
boot = evaluation.get("bootstrap", {})
counts = cascade.get("counts", {})

payload = {
    "run_name": run_name,
    "definition": "Q1 H160 candidate roots; baseline is each Q1 root original order; rerank only original top20.",
    "score_summary": str(score_path),
    "eval_summary": str(eval_path),
    "serving_fallback_summary": str(cascade_path),
    "scoring": {
        "scored_queries_new": coverage.get("scored_queries_new", 0),
        "scored_pairs_new": coverage.get("scored_pairs_new", 0),
        "missing_query_text": coverage.get("missing_query_text", 0),
        "missing_doc_text_queries": coverage.get("missing_doc_text_queries", 0),
        "model_load_seconds": timing.get("model_load_seconds", 0.0),
        "scoring_loop_seconds": timing.get("scoring_loop_seconds", 0.0),
        "pairs_per_second": timing.get("new_pairs_per_second", 0.0),
        "queries_per_second": timing.get("new_queries_per_second", 0.0),
    },
    "score_row_eval": {
        "queries": evaluation.get("query_count", 0),
        "baseline_queries": evaluation.get("baseline_query_count", 0),
        "delta_ndcg_at_20": deltas.get("ndcg@20", 0.0),
        "delta_ndcg_at_20_ci95": [
            boot.get("ndcg@20", {}).get("ci95_low", 0.0),
            boot.get("ndcg@20", {}).get("ci95_high", 0.0),
        ],
        "delta_ndcg_at_10": deltas.get("ndcg@10", 0.0),
        "delta_mrr_at_20": deltas.get("mrr@20", 0.0),
        "delta_hit_at_20": deltas.get("hit@20", 0.0),
        "delta_hit_at_50": deltas.get("hit@50", 0.0),
        "delta_hit_at_100": deltas.get("hit@100", 0.0),
        "win_loss_ndcg_at_20": evaluation.get("win_loss_ndcg@20", {}),
        "paired_by_surface": evaluation.get("paired_by_surface", {}),
        "paired_by_dataset": evaluation.get("paired_by_dataset", {}),
        "noharm": evaluation.get("noharm", {}),
        "coverage": evaluation.get("coverage", {}),
    },
    "serving_fallback": {
        "query_count": cascade.get("query_count", 0),
        "selected_rows": counts.get("selected_rows", 0),
        "emitted_rows": counts.get("emitted_rows", 0),
        "local20_rows": counts.get("action_local20", 0),
        "b800_missing_score_rows": counts.get("action_b800_missing_score", 0),
        "policy_violation_rows": counts.get("policy_violation_rows", 0),
        "delta_ndcg_at_20": cascade.get("deltas", {}).get("ndcg@20", 0.0),
    },
}
summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

lines = [
    f"# RankStage-L Q1 OOD: {run_name}",
    "",
    "- definition: Q1 H160 roots; baseline is original Q1 candidate order; rerank only original top20.",
    "- score-row queries: `{}`".format(payload["score_row_eval"]["queries"]),
    "- delta NDCG@20: `{:+.6f}` CI `[{:+.6f}, {:+.6f}]`".format(
        payload["score_row_eval"]["delta_ndcg_at_20"],
        payload["score_row_eval"]["delta_ndcg_at_20_ci95"][0],
        payload["score_row_eval"]["delta_ndcg_at_20_ci95"][1],
    ),
    "- delta NDCG@10: `{:+.6f}`".format(payload["score_row_eval"]["delta_ndcg_at_10"]),
    "- delta MRR@20: `{:+.6f}`".format(payload["score_row_eval"]["delta_mrr_at_20"]),
    "- delta hit@20/50/100: `{:+.6f}` / `{:+.6f}` / `{:+.6f}`".format(
        payload["score_row_eval"]["delta_hit_at_20"],
        payload["score_row_eval"]["delta_hit_at_50"],
        payload["score_row_eval"]["delta_hit_at_100"],
    ),
    "- scoring throughput: `{:.4f}` pair/s".format(payload["scoring"]["pairs_per_second"]),
    "- missing query/doc text: `{}` / `{}`".format(
        payload["scoring"]["missing_query_text"],
        payload["scoring"]["missing_doc_text_queries"],
    ),
    "- serving fallback local20/B800: `{}` / `{}`".format(
        payload["serving_fallback"]["local20_rows"],
        payload["serving_fallback"]["b800_missing_score_rows"],
    ),
    "",
    "## Surface Deltas",
    "",
    "| surface | queries | delta ndcg@20 | delta ndcg@10 | delta mrr@20 | delta hit@20 |",
    "|---|---:|---:|---:|---:|---:|",
]
for surface, row in sorted(payload["score_row_eval"]["paired_by_surface"].items()):
    d = row.get("deltas", {})
    lines.append(
        "| {} | {} | {:+.6f} | {:+.6f} | {:+.6f} | {:+.6f} |".format(
            surface,
            row.get("queries", 0),
            d.get("ndcg@20", 0.0),
            d.get("ndcg@10", 0.0),
            d.get("mrr@20", 0.0),
            d.get("hit@20", 0.0),
        )
    )
lines.extend([
    "",
    "## Files",
    "",
    "- summary: `{}`".format(summary_path),
    "- score summary: `{}`".format(score_path),
    "- eval summary: `{}`".format(eval_path),
    "- serving fallback summary: `{}`".format(cascade_path),
    "",
])
report_path.write_text("\n".join(lines), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
' \
  "$SCORE_SUMMARY" \
  "$EVAL_SUMMARY" \
  "$CASCADE_SUMMARY" \
  "$SUMMARY_PATH" \
  "$REPORT_PATH" \
  "$RUN_NAME"

echo "[gpu after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[summary] ${SUMMARY_PATH}"
echo "[report] ${REPORT_PATH}"
echo "[done] $(date -Is)"
