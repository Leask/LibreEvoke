#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-qwen4_base_depth100_dense_gate_package_$(date -u +%Y%m%dT%H%M%SZ)}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/${RUN_NAME}}
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}

MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
VALIDATION_RUN_ROOT=${VALIDATION_RUN_ROOT:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z}
TEST_RUN_ROOT=${TEST_RUN_ROOT:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z}
GATE=${GATE:-dense_mean_top20>=2.310690551996231}
SURFACES=${SURFACES:-"mix_dev_fullold qa_heldout"}
EXPECTED_DEPTH=${EXPECTED_DEPTH:-800}
LOCAL_DEPTH=${LOCAL_DEPTH:-100}
RERANK_DEPTH=${RERANK_DEPTH:-100}
EXPECTED_SCORE_DEPTH=${EXPECTED_SCORE_DEPTH:-100}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}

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

surface_args=()
for surface in $SURFACES; do
  surface_args+=(--surface "$surface")
done

echo "[start] $(date -Is)"
echo "[run_name] ${RUN_NAME}"
echo "[output_root] ${OUTPUT_ROOT}"
echo "[gate] ${GATE}"
echo "[rerank_depth] ${RERANK_DEPTH}"
echo "[gpu0 check]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true

mkdir -p "$OUTPUT_ROOT"

if [[ "${SUMMARY_ONLY:-0}" != "1" ]]; then
for SPLIT in validation test; do
  case "$SPLIT" in
    validation)
      SOURCE_RUN_ROOT="$VALIDATION_RUN_ROOT"
      ;;
    test)
      SOURCE_RUN_ROOT="$TEST_RUN_ROOT"
      ;;
  esac

  SOURCE_RUN_NAME=$(basename "$SOURCE_RUN_ROOT")
  CAL_SCORE_PATH="${SOURCE_RUN_ROOT}/calibrated/depth${RERANK_DEPTH}/${SOURCE_RUN_NAME}_${SPLIT}_top100_depth${RERANK_DEPTH}_negative_log_rank_a0p5.scores.jsonl"
  FALLBACK_CAL_SCORE_PATH="${SOURCE_RUN_ROOT}/calibrated/depth20/${SOURCE_RUN_NAME}_${SPLIT}_top100_depth20_negative_log_rank_a0p5.scores.jsonl"
  SPLIT_ROOT="${OUTPUT_ROOT}/${SPLIT}"
  CASCADE_ROOT="${SPLIT_ROOT}/gated_cascade"
  CANDIDATE_ROOT="${SPLIT_ROOT}/candidate_roots"
  MANIFEST_ROOT="${SPLIT_ROOT}/manifest"
  EVAL_ROOT="${SPLIT_ROOT}/eval"
  LABEL="qwen4_base_depth${RERANK_DEPTH}_a0p5_dense_mean_top20_gated_${SPLIT}_v1"
  MANIFEST_NAME="rankstage_l_depth${RERANK_DEPTH}_dense_gate_${SPLIT}_manifest.json"

  if [[ ! -f "$MANIFEST" ]]; then
    echo "missing manifest: $MANIFEST" >&2
    exit 2
  fi
  if [[ ! -f "$CAL_SCORE_PATH" ]]; then
    echo "missing calibrated score rows: $CAL_SCORE_PATH" >&2
    exit 2
  fi
  if [[ ! -f "$FALLBACK_CAL_SCORE_PATH" ]]; then
    echo "missing fallback calibrated score rows: $FALLBACK_CAL_SCORE_PATH" >&2
    exit 2
  fi

  mkdir -p "$CASCADE_ROOT" "$CANDIDATE_ROOT" "$MANIFEST_ROOT" "$EVAL_ROOT"

  echo "[apply-gated-cascade:${SPLIT}] $(date -Is)"
  run_cpu_python scripts/apply_rankstage_l_local20_cascade.py \
    --manifest "$MANIFEST" \
    --candidate-scores "$CAL_SCORE_PATH" \
    --fallback-candidate-scores "$FALLBACK_CAL_SCORE_PATH" \
    --output-root "$CASCADE_ROOT" \
    --label "$LABEL" \
    --split "$SPLIT" \
    "${surface_args[@]}" \
    --rerank-depth "$RERANK_DEPTH" \
    --expected-score-depth "$EXPECTED_SCORE_DEPTH" \
    --fallback-rerank-depth 20 \
    --fallback-expected-score-depth "$EXPECTED_SCORE_DEPTH" \
    --gate "$GATE" \
    --gate-fail-action fallback_score \
    --gate-missing-action fallback_score \
    --missing-score-action b800 \
    --policy-violation-action fail \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --bootstrap-seed "$BOOTSTRAP_SEED"

  echo "[package:${SPLIT}] $(date -Is)"
  run_cpu_python scripts/package_rankstage_l_serving_root.py \
    --manifest "$MANIFEST" \
    --serving-candidate-rows "${CASCADE_ROOT}/${LABEL}_candidate_rows.jsonl" \
    --output-root "$CANDIDATE_ROOT" \
    --split "$SPLIT" \
    --label "$LABEL" \
    "${surface_args[@]}" \
    --expected-depth "$EXPECTED_DEPTH" \
    --local-depth "$LOCAL_DEPTH" \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --bootstrap-seed "$BOOTSTRAP_SEED"

  surface_root_args=()
  for surface in $SURFACES; do
    surface_root_args+=(--surface-root "${surface}=${CANDIDATE_ROOT}/${surface}")
  done

  echo "[manifest:${SPLIT}] $(date -Is)"
  run_cpu_python scripts/build_rankstage_l_manifest.py \
    --output-root "$MANIFEST_ROOT" \
    --manifest-name "$MANIFEST_NAME" \
    "${surface_root_args[@]}"

  echo "[eval:${SPLIT}] $(date -Is)"
  run_cpu_python scripts/eval_rankstage_l.py \
    --manifest "${MANIFEST_ROOT}/${MANIFEST_NAME}" \
    --output-root "$EVAL_ROOT" \
    --candidate-label "${LABEL}_manifest_eval" \
    --split all \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --bootstrap-seed "$BOOTSTRAP_SEED"

  echo "[metric-check:${SPLIT}] $(date -Is)"
  run_cpu_python -c '
import json
import sys
from pathlib import Path

cascade_path = Path(sys.argv[1])
package_path = Path(sys.argv[2])
eval_path = Path(sys.argv[3])
output_path = Path(sys.argv[4])
cascade = json.loads(cascade_path.read_text(encoding="utf-8"))
package = json.loads(package_path.read_text(encoding="utf-8"))
eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))

metric_diffs = {}
for key, package_value in package["metrics"].items():
    eval_value = eval_summary["metrics"].get(key)
    delta = abs(float(package_value) - float(eval_value))
    if delta > 1.0e-12:
        metric_diffs[key] = {"package": package_value, "eval": eval_value, "abs_diff": delta}

delta_diffs = {}
for key, package_value in package["deltas"].items():
    cascade_value = cascade["deltas"].get(key)
    delta = abs(float(package_value) - float(cascade_value))
    if delta > 1.0e-12:
        delta_diffs[key] = {"package": package_value, "cascade": cascade_value, "abs_diff": delta}

payload = {
    "cascade_summary": str(cascade_path),
    "package_summary": str(package_path),
    "eval_summary": str(eval_path),
    "contract_pass": bool(package.get("contract_pass")),
    "metric_match": not metric_diffs,
    "cascade_package_delta_match": not delta_diffs,
    "metric_diffs": metric_diffs,
    "delta_diffs": delta_diffs,
    "counts": package.get("counts", {}),
}
output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, sort_keys=True))
if metric_diffs or delta_diffs or not package.get("contract_pass"):
    raise SystemExit(1)
' \
    "${CASCADE_ROOT}/${LABEL}_summary.json" \
    "${CANDIDATE_ROOT}/${LABEL}_package_summary.json" \
    "${EVAL_ROOT}/${LABEL}_manifest_eval_summary.json" \
    "${SPLIT_ROOT}/${LABEL}_metric_check.json"
done
fi

echo "[summarize] $(date -Is)"
run_cpu_python -c '
import json
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
run_name = sys.argv[2]
payload = {"run_name": run_name, "output_root": str(output_root), "splits": {}}
for split in ("validation", "test"):
    split_root = output_root / split
    checks = list(split_root.glob("*_metric_check.json"))
    packages = list((split_root / "candidate_roots").glob("*_package_summary.json"))
    cascades = list((split_root / "gated_cascade").glob("*_summary.json"))
    if len(checks) != 1 or len(packages) != 1 or len(cascades) != 1:
        raise SystemExit(f"unexpected summary files for {split}")
    check = json.loads(checks[0].read_text(encoding="utf-8"))
    package = json.loads(packages[0].read_text(encoding="utf-8"))
    cascade = json.loads(cascades[0].read_text(encoding="utf-8"))
    payload["splits"][split] = {
        "metric_check": str(checks[0]),
        "package_summary": str(packages[0]),
        "cascade_summary": str(cascades[0]),
        "contract_pass": check["contract_pass"],
        "metric_match": check["metric_match"],
        "cascade_package_delta_match": check["cascade_package_delta_match"],
        "query_count": package["query_count"],
        "delta_ndcg@20": package["deltas"]["ndcg@20"],
        "delta_ndcg@10": package["deltas"]["ndcg@10"],
        "delta_mrr@20": package["deltas"]["mrr@20"],
        "delta_hit@20": package["deltas"]["hit@20"],
        "lost_hit@20": sum(row["lost_hit@20"] for row in package.get("noharm", {}).values()),
        "lost_hit@50": sum(row["lost_hit@50"] for row in package.get("noharm", {}).values()),
        "lost_hit@100": sum(row["lost_hit@100"] for row in package.get("noharm", {}).values()),
        "action_depth100": package["counts"].get("action_depth100", 0),
        "action_local20": package["counts"].get("action_local20", 0),
        "action_b800_missing_score": package["counts"].get("action_b800_missing_score", 0),
        "action_b800_gate_fallback": package["counts"].get("action_b800_gate_fallback", 0),
        "gate_pass_rows": cascade["counts"].get("gate_pass_rows", 0),
        "gate_fail_rows": cascade["counts"].get("gate_fail_rows", 0),
        "violation_rows": package["counts"].get("violation_rows", 0),
    }

summary_path = output_root / "p12_depth100_dense_gate_package_summary.json"
report_path = output_root / "p12_depth100_dense_gate_package_report.md"
payload["outputs"] = {"summary": str(summary_path), "report": str(report_path)}
summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
lines = [
    f"# RankStage-L P12 Depth100 Dense Gate Package: {run_name}",
    "",
    f"- output_root: `{output_root}`",
    "",
    "| split | queries | depth100 | local20 fallback | missing-score b800 | delta ndcg@20 | delta hit@20 | lost hit@20 | contract | metric match |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
]
for split, row in payload["splits"].items():
    lines.append(
        "| {} | {} | {} | {} | {} | {:+.6f} | {:+.6f} | {} | {} | {} |".format(
            split,
            row["query_count"],
            row["action_depth100"],
            row["action_local20"],
            row["action_b800_missing_score"],
            row["delta_ndcg@20"],
            row["delta_hit@20"],
            row["lost_hit@20"],
            row["contract_pass"],
            row["metric_match"],
        )
    )
lines.extend(["", "## Files", ""])
for split, row in payload["splits"].items():
    lines.append(f"### {split}")
    for key in ("cascade_summary", "package_summary", "metric_check"):
        lines.append(f"- `{key}`: `{row[key]}`")
    lines.append("")
report_path.write_text("\n".join(lines), encoding="utf-8")
print(json.dumps(payload["outputs"], indent=2, sort_keys=True))
' \
  "$OUTPUT_ROOT" \
  "$RUN_NAME"

echo "[gpu after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
echo "[summary] ${OUTPUT_ROOT}/p12_depth100_dense_gate_package_summary.json"
echo "[report] ${OUTPUT_ROOT}/p12_depth100_dense_gate_package_report.md"
echo "[done] $(date -Is)"
