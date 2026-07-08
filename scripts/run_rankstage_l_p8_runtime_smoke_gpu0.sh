#!/usr/bin/env bash
set -euo pipefail

RUN_ID=${RUN_ID:-qwen4_base_a0p5_runtime_smoke_$(date -u +%Y%m%dT%H%M%SZ)}
MODEL_ID=${MODEL_ID:-qwen4_base_nofinetune_local20_runtime}
MODEL_PATH=${MODEL_PATH:-/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5}
MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-p8-runtime-smoke-v1/${RUN_ID}}
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}
SPLIT=${SPLIT:-validation}
SURFACES=${SURFACES:-"mix_dev_fullold qa_heldout"}

TOP_K=${TOP_K:-20}
RERANK_DEPTH=${RERANK_DEPTH:-20}
EXPECTED_SCORE_DEPTH=${EXPECTED_SCORE_DEPTH:-20}
MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-16}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_LENGTH=${MAX_LENGTH:-512}
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
PAD_TO_MULTIPLE_OF=${PAD_TO_MULTIPLE_OF:-8}
PRIOR=${PRIOR:-negative_log_rank}
ALPHA=${ALPHA:-0.5}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-200}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}

SCORE_ROOT="${OUTPUT_ROOT}/score"
CAL_ROOT="${OUTPUT_ROOT}/calibrated"
CASCADE_ROOT="${OUTPUT_ROOT}/cascade"
REPORT_PATH="${OUTPUT_ROOT}/runtime_smoke_report.md"
SUMMARY_PATH="${OUTPUT_ROOT}/runtime_smoke_summary.json"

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
LABEL_PREFIX="${RUN_ID}_${SPLIT}_top${TOP_K}_local20"
CAL_LABEL="${LABEL_PREFIX}_${PRIOR}_a${ALPHA_LABEL}"
CAL_SCORE_PATH="${CAL_ROOT}/${CAL_LABEL}.scores.jsonl"
CASCADE_LABEL="${RUN_ID}_${SPLIT}_top${TOP_K}_local20_${PRIOR}_a${ALPHA_LABEL}_runtime_smoke"
CASCADE_SUMMARY="${CASCADE_ROOT}/${CASCADE_LABEL}_summary.json"

mkdir -p "$SCORE_ROOT" "$CAL_ROOT" "$CASCADE_ROOT"

surface_args=()
for surface in $SURFACES; do
  surface_args+=(--surface "$surface")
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
echo "[run_id] ${RUN_ID}"
echo "[model_path] ${MODEL_PATH}"
echo "[output_root] ${OUTPUT_ROOT}"
echo "[gpu0 before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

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

echo "[cascade-fallback-contract:${SPLIT}] $(date -Is)"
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

score_summary_path = Path(sys.argv[1])
cascade_summary_path = Path(sys.argv[2])
summary_path = Path(sys.argv[3])
report_path = Path(sys.argv[4])
run_id = sys.argv[5]

score = json.loads(score_summary_path.read_text(encoding="utf-8"))
cascade = json.loads(cascade_summary_path.read_text(encoding="utf-8"))
diagnostics = score["diagnostics"]
timing = diagnostics.get("timing", {})
counts = cascade.get("counts", {})

scored_queries = int(diagnostics.get("scored_queries_new", 0))
scored_pairs = int(diagnostics.get("scored_pairs_new", 0))
fallback_rows = int(counts.get("action_b800_missing_score", 0))
local20_rows = int(counts.get("action_local20", 0))
selected_rows = int(counts.get("selected_rows", 0))
emitted_rows = int(counts.get("emitted_rows", 0))
policy_violation_rows = int(counts.get("policy_violation_rows", 0))

payload = {
    "run_id": run_id,
    "score_summary": str(score_summary_path),
    "cascade_summary": str(cascade_summary_path),
    "runtime": {
        "host": "homeai",
        "docker_image": "q1-pplx-embed:st",
        "gpu": "gpu0 only",
        "cuda_visible_devices": "0",
        "torch_dtype": score.get("torch_dtype"),
        "attn_implementation": score.get("attn_implementation"),
        "batch_size": score.get("batch_size"),
        "max_length": score.get("max_length"),
        "top_k": score.get("top_k"),
        "max_queries_per_surface": score.get("max_queries_per_surface"),
    },
    "scoring": {
        "scored_queries_new": scored_queries,
        "scored_pairs_new": scored_pairs,
        "model_load_seconds": timing.get("model_load_seconds", 0.0),
        "scoring_loop_seconds": timing.get("scoring_loop_seconds", 0.0),
        "new_queries_per_second": timing.get("new_queries_per_second", 0.0),
        "new_pairs_per_second": timing.get("new_pairs_per_second", 0.0),
        "query_seconds_p50": timing.get("scoring_query_seconds_p50", 0.0),
        "query_seconds_p95": timing.get("scoring_query_seconds_p95", 0.0),
        "query_seconds_max": timing.get("scoring_query_seconds_max", 0.0),
        "missing_query_text": diagnostics.get("missing_query_text", 0),
        "missing_doc_text_queries": diagnostics.get("missing_doc_text_queries", 0),
    },
    "fallback_contract": {
        "selected_rows": selected_rows,
        "emitted_rows": emitted_rows,
        "local20_rows": local20_rows,
        "b800_missing_score_rows": fallback_rows,
        "policy_violation_rows": policy_violation_rows,
        "pass": (
            scored_queries > 0
            and local20_rows == scored_queries
            and emitted_rows == selected_rows
            and fallback_rows == selected_rows - scored_queries
            and policy_violation_rows == 0
        ),
    },
}
payload["pass"] = (
    payload["scoring"]["scored_queries_new"] > 0
    and payload["scoring"]["scored_pairs_new"] > 0
    and payload["scoring"]["missing_query_text"] == 0
    and payload["scoring"]["missing_doc_text_queries"] == 0
    and payload["fallback_contract"]["pass"]
)
summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

lines = [
    f"# RankStage-L P8 Runtime Smoke: {run_id}",
    "",
    "- pass: `{}`".format(payload["pass"]),
    "- scored queries: `{}`".format(scored_queries),
    "- scored pairs: `{}`".format(scored_pairs),
    "- model load seconds: `{:.3f}`".format(payload["scoring"]["model_load_seconds"]),
    "- scoring loop seconds: `{:.3f}`".format(payload["scoring"]["scoring_loop_seconds"]),
    "- query throughput: `{:.4f}` q/s".format(payload["scoring"]["new_queries_per_second"]),
    "- pair throughput: `{:.4f}` pair/s".format(payload["scoring"]["new_pairs_per_second"]),
    "- query p50/p95/max seconds: `{:.3f}` / `{:.3f}` / `{:.3f}`".format(
        payload["scoring"]["query_seconds_p50"],
        payload["scoring"]["query_seconds_p95"],
        payload["scoring"]["query_seconds_max"],
    ),
    "- fallback contract pass: `{}`".format(payload["fallback_contract"]["pass"]),
    "- fallback rows: `{}`".format(fallback_rows),
    "- local20 rows: `{}`".format(local20_rows),
    "- summary: `{}`".format(summary_path),
    "- score summary: `{}`".format(score_summary_path),
    "- cascade summary: `{}`".format(cascade_summary_path),
    "",
]
report_path.write_text("\n".join(lines), encoding="utf-8")
print(json.dumps(payload, indent=2, sort_keys=True))
if not payload["pass"]:
    raise SystemExit(1)
' \
  "$SCORE_SUMMARY" \
  "$CASCADE_SUMMARY" \
  "$SUMMARY_PATH" \
  "$REPORT_PATH" \
  "$RUN_ID"

echo "[gpu0 after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[summary] ${SUMMARY_PATH}"
echo "[report] ${REPORT_PATH}"
echo "[done] $(date -Is)"
