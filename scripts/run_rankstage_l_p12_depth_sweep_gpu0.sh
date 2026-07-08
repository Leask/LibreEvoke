#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-qwen4_base_p12_depth_sweep_$(date -u +%Y%m%dT%H%M%SZ)}
MODEL_ID=${MODEL_ID:-qwen4_base_nofinetune_p12_depth_sweep}
MODEL_PATH=${MODEL_PATH:-/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5}
MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1}
RUN_ROOT="${OUTPUT_ROOT}/${RUN_NAME}"
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}

SPLIT=${SPLIT:-validation}
SURFACES=${SURFACES:-"mix_dev_fullold qa_heldout"}
TOP_K=${TOP_K:-100}
DEPTHS=${DEPTHS:-"20 50 100"}
ALPHAS=${ALPHAS:-"0 0.25 0.5 0.75 1 1.5 2 3"}
MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-128}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_LENGTH=${MAX_LENGTH:-512}
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
PAD_TO_MULTIPLE_OF=${PAD_TO_MULTIPLE_OF:-8}
PRIOR=${PRIOR:-negative_log_rank}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}

SCORE_ROOT="${RUN_ROOT}/score"
CAL_ROOT="${RUN_ROOT}/calibrated"
EVAL_ROOT="${RUN_ROOT}/eval"
SWEEP_ROOT="${RUN_ROOT}/sweep"
mkdir -p "$SCORE_ROOT" "$CAL_ROOT" "$EVAL_ROOT" "$SWEEP_ROOT"

SUBSET_LABEL="qall"
if [[ "$MAX_QUERIES_PER_SURFACE" -gt 0 ]]; then
  SUBSET_LABEL="q${MAX_QUERIES_PER_SURFACE}"
fi
SCORE_LABEL="${MODEL_ID}_top${TOP_K}_${SPLIT}_${SUBSET_LABEL}_smoke"
SCORE_PATH="${SCORE_ROOT}/${SCORE_LABEL}.scores.jsonl"
SCORE_SUMMARY="${SCORE_ROOT}/${SCORE_LABEL}.summary.json"

surface_args=()
for surface in $SURFACES; do
  surface_args+=(--surface "$surface")
done

alpha_args=()
for alpha in $ALPHAS; do
  alpha_args+=(--alpha "$alpha")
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
    -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-}" \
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
echo "[run_root] ${RUN_ROOT}"
echo "[split] ${SPLIT}"
echo "[surfaces] ${SURFACES}"
echo "[top_k] ${TOP_K}"
echo "[depths] ${DEPTHS}"
echo "[alphas] ${ALPHAS}"
echo "[gpu before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

echo "[score:${SPLIT}:top${TOP_K}] $(date -Is)"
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
  --missing-doc-action low_score \
  --resume \
  --flush-every 1

for depth in $DEPTHS; do
  DEPTH_CAL_ROOT="${CAL_ROOT}/depth${depth}"
  DEPTH_EVAL_ROOT="${EVAL_ROOT}/depth${depth}"
  LABEL_PREFIX="${RUN_NAME}_${SPLIT}_top${TOP_K}_depth${depth}"
  mkdir -p "$DEPTH_CAL_ROOT" "$DEPTH_EVAL_ROOT"

  echo "[calibrate:depth${depth}] $(date -Is)"
  run_cpu_python scripts/calibrate_rankstage_l_scores.py \
    --candidate-scores "$SCORE_PATH" \
    --output-root "$DEPTH_CAL_ROOT" \
    --label-prefix "$LABEL_PREFIX" \
    --prior "$PRIOR" \
    "${alpha_args[@]}" \
    --depth "$depth"

  for alpha in $ALPHAS; do
    alpha_label=$(python3 - "$alpha" <<'PY'
import sys
print(f'{float(sys.argv[1]):g}'.replace('-', 'm').replace('.', 'p'))
PY
)
    CAL_LABEL="${LABEL_PREFIX}_${PRIOR}_a${alpha_label}"
    CAL_SCORE_PATH="${DEPTH_CAL_ROOT}/${CAL_LABEL}.scores.jsonl"
    echo "[eval:depth${depth}:alpha${alpha}] $(date -Is)"
    run_cpu_python scripts/eval_rankstage_l.py \
      --manifest "$MANIFEST" \
      --output-root "$DEPTH_EVAL_ROOT" \
      --candidate-scores "$CAL_SCORE_PATH" \
      --candidate-label "$CAL_LABEL" \
      --split "$SPLIT" \
      "${surface_args[@]}" \
      --rerank-depth "$depth" \
      --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
      --bootstrap-seed "$BOOTSTRAP_SEED"
  done
done

echo "[summarize] $(date -Is)"
run_cpu_python -c '
import csv
import json
import sys
from pathlib import Path

score_summary = Path(sys.argv[1])
eval_root = Path(sys.argv[2])
sweep_root = Path(sys.argv[3])
run_name = sys.argv[4]
depths = sys.argv[5].split()
alphas = sys.argv[6].split()
prior = sys.argv[7]
split = sys.argv[8]
top_k = sys.argv[9]

rows = []
for depth in depths:
    depth_root = eval_root / f"depth{depth}"
    for alpha in alphas:
        alpha_label = f"{float(alpha):g}".replace("-", "m").replace(".", "p")
        label = f"{run_name}_{split}_top{top_k}_depth{depth}_{prior}_a{alpha_label}"
        path = depth_root / f"{label}_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        boot = summary.get("bootstrap", {}).get("ndcg@20", {})
        deltas = summary.get("deltas", {})
        noharm = summary.get("noharm", {})
        lost20 = sum(int(row.get("lost_hit@20", 0)) for row in noharm.values())
        lost50 = sum(int(row.get("lost_hit@50", 0)) for row in noharm.values())
        lost100 = sum(int(row.get("lost_hit@100", 0)) for row in noharm.values())
        rows.append({
            "depth": int(depth),
            "alpha": float(alpha),
            "summary": str(path),
            "queries": int(summary.get("query_count", 0)),
            "delta_ndcg@20": float(deltas.get("ndcg@20", 0.0)),
            "ci95_low_ndcg@20": float(boot.get("ci95_low", 0.0)),
            "ci95_high_ndcg@20": float(boot.get("ci95_high", 0.0)),
            "delta_ndcg@10": float(deltas.get("ndcg@10", 0.0)),
            "delta_mrr@20": float(deltas.get("mrr@20", 0.0)),
            "delta_hit@20": float(deltas.get("hit@20", 0.0)),
            "delta_hit@50": float(deltas.get("hit@50", 0.0)),
            "delta_hit@100": float(deltas.get("hit@100", 0.0)),
            "lost_hit@20": lost20,
            "lost_hit@50": lost50,
            "lost_hit@100": lost100,
            "win_loss_ndcg@20": summary.get("win_loss_ndcg@20", {}),
        })

rows.sort(key=lambda row: (-row["delta_ndcg@20"], row["lost_hit@20"], -row["delta_hit@20"]))
sweep_root.mkdir(parents=True, exist_ok=True)
csv_path = sweep_root / "p12_depth_sweep_results.csv"
with csv_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

payload = {
    "run_name": run_name,
    "split": split,
    "score_summary": str(score_summary),
    "best_by_ndcg@20": rows[:10],
    "best_no_lost_hit@20": [row for row in rows if row["lost_hit@20"] == 0][:10],
    "outputs": {
        "csv": str(csv_path),
        "summary": str(sweep_root / "p12_depth_sweep_summary.json"),
        "report": str(sweep_root / "p12_depth_sweep_report.md"),
    },
}
Path(payload["outputs"]["summary"]).write_text(
    json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

lines = [
    f"# RankStage-L P12 Depth Sweep: {run_name}",
    "",
    f"- split: `{split}`",
    f"- score_summary: `{score_summary}`",
    "",
    "## Best by NDCG@20",
    "",
    "| depth | alpha | queries | delta ndcg@20 | ci95 | delta hit@20 | lost hit@20 | delta ndcg@10 | delta mrr@20 |",
    "|---:|---:|---:|---:|---|---:|---:|---:|---:|",
]
for row in rows[:12]:
    lines.append(
        "| {depth} | {alpha:g} | {queries} | {delta_ndcg@20:+.6f} | "
        "[{ci95_low_ndcg@20:+.6f}, {ci95_high_ndcg@20:+.6f}] | "
        "{delta_hit@20:+.6f} | {lost_hit@20} | {delta_ndcg@10:+.6f} | {delta_mrr@20:+.6f} |".format(**row)
    )
lines.extend([
    "",
    "## Best With No Lost Hit@20",
    "",
    "| depth | alpha | queries | delta ndcg@20 | delta hit@20 | lost hit@20 |",
    "|---:|---:|---:|---:|---:|---:|",
])
for row in payload["best_no_lost_hit@20"][:12]:
    lines.append(
        "| {depth} | {alpha:g} | {queries} | {delta_ndcg@20:+.6f} | "
        "{delta_hit@20:+.6f} | {lost_hit@20} |".format(**row)
    )
lines.extend([
    "",
    "## Outputs",
    "",
    f"- csv: `{csv_path}`",
    "- summary: `{}`".format(payload["outputs"]["summary"]),
    "",
])
Path(payload["outputs"]["report"]).write_text("\n".join(lines), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
' \
  "$SCORE_SUMMARY" \
  "$EVAL_ROOT" \
  "$SWEEP_ROOT" \
  "$RUN_NAME" \
  "$DEPTHS" \
  "$ALPHAS" \
  "$PRIOR" \
  "$SPLIT" \
  "$TOP_K"

echo "[gpu after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[summary] ${SWEEP_ROOT}/p12_depth_sweep_summary.json"
echo "[report] ${SWEEP_ROOT}/p12_depth_sweep_report.md"
echo "[done] $(date -Is)"
