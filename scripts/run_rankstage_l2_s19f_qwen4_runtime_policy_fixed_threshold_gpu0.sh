#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-s19f_qwen4_runtime_policy_fixed_t084_$(date -u +%Y%m%dT%H%M%SZ)}
LEDGER_SOURCE_ROOT=${LEDGER_SOURCE_ROOT:-/home/huoju/leask/runs/rankstage-l2-s19-policy-v1/s19c_qwen4_action_policy_cf_20260706T213904Z}
LEDGER_SOURCE_RUN_NAME=${LEDGER_SOURCE_RUN_NAME:-$(basename "$LEDGER_SOURCE_ROOT")}
POLICY_SOURCE_ROOT=${POLICY_SOURCE_ROOT:-/home/huoju/leask/runs/rankstage-l2-s19-policy-v1/s19e_qwen4_runtime_feature_policy_20260706T231240Z}
POLICY_SOURCE_RUN_NAME=${POLICY_SOURCE_RUN_NAME:-$(basename "$POLICY_SOURCE_ROOT")}
LOG_PATH=${LOG_PATH:-/home/huoju/leask/logs/rankstage_l2_s19f_${RUN_NAME}.log}
ENABLE_SELF_LOG=${ENABLE_SELF_LOG:-1}

if [[ "$ENABLE_SELF_LOG" == "1" && "${RANKSTAGE_L2_SELF_LOG:-0}" != "1" ]]; then
  mkdir -p "$(dirname "$LOG_PATH")"
  export RANKSTAGE_L2_SELF_LOG=1
  exec > >(tee -a "$LOG_PATH") 2>&1
fi

MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l2-s19-policy-v1/${RUN_NAME}}
SURFACES=${SURFACES:-"mix_dev_fullold qa_heldout"}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}
DEPTH100_THRESHOLD=${DEPTH100_THRESHOLD:-0.84}
LOCAL20_THRESHOLD=${LOCAL20_THRESHOLD:-0.0}

QWEN4_VALIDATION_DEPTH100_SCORE=${QWEN4_VALIDATION_DEPTH100_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/calibrated/depth100/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z_validation_top100_depth100_negative_log_rank_a0p5.scores.jsonl}
QWEN4_VALIDATION_LOCAL20_SCORE=${QWEN4_VALIDATION_LOCAL20_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/calibrated/depth20/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z_validation_top100_depth20_negative_log_rank_a0p5.scores.jsonl}
QWEN4_TEST_DEPTH100_SCORE=${QWEN4_TEST_DEPTH100_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/calibrated/depth100/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z_test_top100_depth100_negative_log_rank_a0p5.scores.jsonl}
QWEN4_TEST_LOCAL20_SCORE=${QWEN4_TEST_LOCAL20_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/calibrated/depth20/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z_test_top100_depth20_negative_log_rank_a0p5.scores.jsonl}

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

primary_score_for_split() {
  case "$1" in
    validation) printf '%s\n' "$QWEN4_VALIDATION_DEPTH100_SCORE" ;;
    test) printf '%s\n' "$QWEN4_TEST_DEPTH100_SCORE" ;;
    *) echo "unsupported split: $1" >&2; return 1 ;;
  esac
}

fallback_score_for_split() {
  case "$1" in
    validation) printf '%s\n' "$QWEN4_VALIDATION_LOCAL20_SCORE" ;;
    test) printf '%s\n' "$QWEN4_TEST_LOCAL20_SCORE" ;;
    *) echo "unsupported split: $1" >&2; return 1 ;;
  esac
}

echo "[start] $(date -Is)"
echo "[run_name] ${RUN_NAME}"
echo "[ledger_source_root] ${LEDGER_SOURCE_ROOT}"
echo "[policy_source_root] ${POLICY_SOURCE_ROOT}"
echo "[output_root] ${OUTPUT_ROOT}"
echo "[log_path] ${LOG_PATH}"
echo "[thresholds] depth100=${DEPTH100_THRESHOLD} local20=${LOCAL20_THRESHOLD}"
echo "[gpu_policy] S19f fixed-threshold policy is CPU-only; no GPU container is launched"
echo "[gpu0 before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true

LEDGER_ROOT="${LEDGER_SOURCE_ROOT}/ledger"
POLICY_ROOT="${POLICY_SOURCE_ROOT}/policy_runtime"
THRESHOLD_ROOT="${OUTPUT_ROOT}/threshold"
mkdir -p "$THRESHOLD_ROOT"

VALIDATION_LEDGER="${LEDGER_ROOT}/${LEDGER_SOURCE_RUN_NAME}_validation_qwen4_query_ledger.csv"
TEST_LEDGER="${LEDGER_ROOT}/${LEDGER_SOURCE_RUN_NAME}_test_qwen4_query_ledger.csv"
VALIDATION_PRED="${POLICY_ROOT}/${POLICY_SOURCE_RUN_NAME}_runtime_policy_${LEDGER_SOURCE_RUN_NAME}_validation_qwen4_query_ledger_predictions.csv"
TEST_PRED="${POLICY_ROOT}/${POLICY_SOURCE_RUN_NAME}_runtime_policy_${LEDGER_SOURCE_RUN_NAME}_test_qwen4_query_ledger_predictions.csv"

echo "[fixed-threshold-actions] $(date -Is)"
run_cpu_python scripts/sweep_rankstage_l2_action_policy_thresholds.py \
  --selection-name validation \
  --selection-ledger "$VALIDATION_LEDGER" \
  --selection-predictions "$VALIDATION_PRED" \
  --eval-ledger "validation=${VALIDATION_LEDGER}" \
  --eval-ledger "test=${TEST_LEDGER}" \
  --eval-predictions "validation=${VALIDATION_PRED}" \
  --eval-predictions "test=${TEST_PRED}" \
  --output-root "$THRESHOLD_ROOT" \
  --label "${RUN_NAME}_threshold" \
  --depth100-threshold "$DEPTH100_THRESHOLD" \
  --local20-threshold "$LOCAL20_THRESHOLD"

for split in validation test; do
  ACTIONS="${THRESHOLD_ROOT}/${RUN_NAME}_threshold_${split}_threshold_actions.csv"
  CASCADE_ROOT="${OUTPUT_ROOT}/${split}/learned_cascade"
  PACKAGE_ROOT="${OUTPUT_ROOT}/${split}/candidate_roots"
  MANIFEST_ROOT="${OUTPUT_ROOT}/${split}/manifest"
  EVAL_ROOT="${OUTPUT_ROOT}/${split}/eval"
  CASCADE_LABEL="${RUN_NAME}_${split}_fixed_threshold_policy"
  MANIFEST_NAME="rankstage_l2_s19f_${split}_fixed_threshold_policy_manifest.json"

  echo "[apply-fixed-threshold-policy:${split}] $(date -Is)"
  run_cpu_python scripts/apply_rankstage_l2_learned_policy_cascade.py \
    --manifest "$MANIFEST" \
    --primary-candidate-scores "$(primary_score_for_split "$split")" \
    --fallback-candidate-scores "$(fallback_score_for_split "$split")" \
    --policy-predictions "$ACTIONS" \
    --output-root "$CASCADE_ROOT" \
    --label "$CASCADE_LABEL" \
    --split "$split" \
    "${surface_args[@]}" \
    --primary-rerank-depth 100 \
    --fallback-rerank-depth 20 \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --bootstrap-seed "$BOOTSTRAP_SEED"

  echo "[package:${split}] $(date -Is)"
  run_cpu_python scripts/package_rankstage_l_serving_root.py \
    --manifest "$MANIFEST" \
    --serving-candidate-rows "${CASCADE_ROOT}/${CASCADE_LABEL}_candidate_rows.jsonl" \
    --output-root "$PACKAGE_ROOT" \
    --split "$split" \
    --label "$CASCADE_LABEL" \
    "${surface_args[@]}" \
    --expected-depth 800 \
    --local-depth 100 \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --bootstrap-seed "$BOOTSTRAP_SEED"

  surface_root_args=()
  for surface in $SURFACES; do
    surface_root_args+=(--surface-root "${surface}=${PACKAGE_ROOT}/${surface}")
  done

  echo "[manifest:${split}] $(date -Is)"
  run_cpu_python scripts/build_rankstage_l_manifest.py \
    --output-root "$MANIFEST_ROOT" \
    --manifest-name "$MANIFEST_NAME" \
    "${surface_root_args[@]}"

  echo "[eval:${split}] $(date -Is)"
  run_cpu_python scripts/eval_rankstage_l.py \
    --manifest "${MANIFEST_ROOT}/${MANIFEST_NAME}" \
    --output-root "$EVAL_ROOT" \
    --candidate-label "${CASCADE_LABEL}_manifest_eval" \
    --split all \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --bootstrap-seed "$BOOTSTRAP_SEED"

  echo "[metric-check:${split}] $(date -Is)"
  run_cpu_python -c '
import json
import sys
from pathlib import Path

package_path = Path(sys.argv[1])
eval_path = Path(sys.argv[2])
output_path = Path(sys.argv[3])
package = json.loads(package_path.read_text(encoding="utf-8"))
eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))
metric_diffs = {}
for key, package_value in package["metrics"].items():
    eval_value = eval_summary["metrics"].get(key)
    delta = abs(float(package_value) - float(eval_value))
    if delta > 1.0e-12:
        metric_diffs[key] = {"package": package_value, "eval": eval_value, "abs_diff": delta}
payload = {
    "package_summary": str(package_path),
    "eval_summary": str(eval_path),
    "contract_pass": bool(package.get("contract_pass")),
    "metric_match": not metric_diffs,
    "metric_diffs": metric_diffs,
    "counts": package.get("counts", {}),
}
output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, sort_keys=True))
if metric_diffs or not package.get("contract_pass"):
    raise SystemExit(1)
' \
    "${PACKAGE_ROOT}/${CASCADE_LABEL}_package_summary.json" \
    "${EVAL_ROOT}/${CASCADE_LABEL}_manifest_eval_summary.json" \
    "${OUTPUT_ROOT}/${split}/${CASCADE_LABEL}_metric_check.json"
done

echo "[summarize] $(date -Is)"
python3 - "$OUTPUT_ROOT" "$RUN_NAME" "$DEPTH100_THRESHOLD" "$LOCAL20_THRESHOLD" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
run_name = sys.argv[2]
depth_threshold = float(sys.argv[3])
local_threshold = float(sys.argv[4])
threshold_summary = root / 'threshold' / f'{run_name}_threshold_summary.json'
threshold = json.loads(threshold_summary.read_text(encoding='utf-8'))
payload = {
    'run_name': run_name,
    'output_root': str(root),
    'threshold_summary': str(threshold_summary),
    'selected_thresholds': {
        'depth100_threshold': depth_threshold,
        'local20_threshold': local_threshold,
    },
    'threshold_evals': threshold['evals'],
    'splits': {},
}
for split in ('validation', 'test'):
    cascade_label = f'{run_name}_{split}_fixed_threshold_policy'
    package_summary = root / split / 'candidate_roots' / f'{cascade_label}_package_summary.json'
    cascade_summary = root / split / 'learned_cascade' / f'{cascade_label}_summary.json'
    metric_check = root / split / f'{cascade_label}_metric_check.json'
    package = json.loads(package_summary.read_text(encoding='utf-8'))
    cascade = json.loads(cascade_summary.read_text(encoding='utf-8'))
    check = json.loads(metric_check.read_text(encoding='utf-8'))
    payload['splits'][split] = {
        'cascade_summary': str(cascade_summary),
        'package_summary': str(package_summary),
        'metric_check': str(metric_check),
        'contract_pass': check['contract_pass'],
        'metric_match': check['metric_match'],
        'query_count': package['query_count'],
        'delta_ndcg@20': package['deltas']['ndcg@20'],
        'delta_hit@20': package['deltas']['hit@20'],
        'lost_hit@20': sum(row['lost_hit@20'] for row in package.get('noharm', {}).values()),
        'lost_hit@50': sum(row['lost_hit@50'] for row in package.get('noharm', {}).values()),
        'lost_hit@100': sum(row['lost_hit@100'] for row in package.get('noharm', {}).values()),
        'action_depth100': package['counts'].get('action_depth100', 0),
        'action_local20': package['counts'].get('action_local20', 0),
        'action_b800_gate_fallback': package['counts'].get('action_b800_gate_fallback', 0),
        'action_b800_missing_score': package['counts'].get('action_b800_missing_score', 0),
        'cascade_counts': cascade.get('counts', {}),
    }
summary_path = root / f'{run_name}_s19f_summary.json'
report_path = root / f'{run_name}_s19f_report.zh.md'
payload['outputs'] = {'summary': str(summary_path), 'report': str(report_path)}
summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
lines = [
    f'# RankStage-L2 S19f Fixed Threshold Policy: {run_name}',
    '',
    f'- output_root: `{root}`',
    f'- threshold_summary: `{threshold_summary}`',
    f'- depth100 threshold: `{depth_threshold}`',
    f'- local20 threshold: `{local_threshold}`',
    '',
    '| split | queries | depth100 | local20 | fallback | delta ndcg@20 | delta hit@20 | lost hit@20 | lost hit@50 | contract | metric match |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|',
]
for split, row in payload['splits'].items():
    fallback = row['action_b800_gate_fallback'] + row['action_b800_missing_score']
    lines.append(
        '| {} | {} | {} | {} | {} | {:+.6f} | {:+.6f} | {} | {} | {} | {} |'.format(
            split,
            row['query_count'],
            row['action_depth100'],
            row['action_local20'],
            fallback,
            row['delta_ndcg@20'],
            row['delta_hit@20'],
            row['lost_hit@20'],
            row['lost_hit@50'],
            row['contract_pass'],
            row['metric_match'],
        )
    )
report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps(payload['outputs'], ensure_ascii=False, sort_keys=True))
PY

echo "[gpu0 after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
echo "[summary] ${OUTPUT_ROOT}/${RUN_NAME}_s19f_summary.json"
echo "[report] ${OUTPUT_ROOT}/${RUN_NAME}_s19f_report.zh.md"
echo "[done] $(date -Is)"
