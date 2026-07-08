#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-s19c_qwen4_action_policy_cf_$(date -u +%Y%m%dT%H%M%SZ)}
LOG_PATH=${LOG_PATH:-/home/huoju/leask/logs/rankstage_l2_s19c_${RUN_NAME}.log}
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
TRAIN_MAX_QUERIES_PER_SURFACE=${TRAIN_MAX_QUERIES_PER_SURFACE:-512}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}

QWEN4_TRAIN_RAW_SCORE=${QWEN4_TRAIN_RAW_SCORE:-/home/huoju/leask/runs/rankstage-l-p3-slate-dataset-v1/train_qall_teacher_scores_Qwen3-Reranker-4B-fixedtok/Qwen3-Reranker-4B-fixedtok_top100_train_qall_smoke.scores.jsonl}
QWEN4_VALIDATION_RAW_SCORE=${QWEN4_VALIDATION_RAW_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/score/qwen4_base_nofinetune_p12_depth_sweep_top100_validation_qall_smoke.scores.jsonl}
QWEN4_TEST_RAW_SCORE=${QWEN4_TEST_RAW_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/score/qwen4_base_nofinetune_p12_depth_sweep_top100_test_qall_smoke.scores.jsonl}
QWEN4_VALIDATION_DEPTH100_SCORE=${QWEN4_VALIDATION_DEPTH100_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/calibrated/depth100/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z_validation_top100_depth100_negative_log_rank_a0p5.scores.jsonl}
QWEN4_VALIDATION_LOCAL20_SCORE=${QWEN4_VALIDATION_LOCAL20_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/calibrated/depth20/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z_validation_top100_depth20_negative_log_rank_a0p5.scores.jsonl}
QWEN4_TEST_DEPTH100_SCORE=${QWEN4_TEST_DEPTH100_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/calibrated/depth100/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z_test_top100_depth100_negative_log_rank_a0p5.scores.jsonl}
QWEN4_TEST_LOCAL20_SCORE=${QWEN4_TEST_LOCAL20_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/calibrated/depth20/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z_test_top100_depth20_negative_log_rank_a0p5.scores.jsonl}
P14_VALIDATION_PACKAGE=${P14_VALIDATION_PACKAGE:-/home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/qwen4_base_depth100_top50safe_combo_package_v1_20260705T204833Z/validation/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_validation_v1_candidate_rows.jsonl}
P14_TEST_PACKAGE=${P14_TEST_PACKAGE:-/home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/qwen4_base_depth100_top50safe_combo_package_v1_20260705T204833Z/test/gated_cascade/qwen4_base_depth100_a0p5_dense_mean_top20_gated_test_v1_candidate_rows.jsonl}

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

score_path_for_split() {
  case "$1" in
    train) printf '%s\n' "$QWEN4_TRAIN_RAW_SCORE" ;;
    validation) printf '%s\n' "$QWEN4_VALIDATION_RAW_SCORE" ;;
    test) printf '%s\n' "$QWEN4_TEST_RAW_SCORE" ;;
    *) echo "unsupported split: $1" >&2; return 1 ;;
  esac
}

package_path_for_split() {
  case "$1" in
    validation) printf '%s\n' "$P14_VALIDATION_PACKAGE" ;;
    test) printf '%s\n' "$P14_TEST_PACKAGE" ;;
    *) echo "unsupported split: $1" >&2; return 1 ;;
  esac
}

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
echo "[output_root] ${OUTPUT_ROOT}"
echo "[log_path] ${LOG_PATH}"
echo "[gpu_policy] S19 policy smoke is CPU-only; no GPU container is launched"
echo "[gpu0 before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true

LEDGER_ROOT="${OUTPUT_ROOT}/ledger"
POLICY_ROOT="${OUTPUT_ROOT}/policy"
mkdir -p "$LEDGER_ROOT" "$POLICY_ROOT"

echo "[ledger:train] $(date -Is)"
run_cpu_python scripts/build_rankstage_l2_skill_ledger.py \
  --manifest "$MANIFEST" \
  --label "${RUN_NAME}_train_qwen4" \
  --split train \
  --output-root "$LEDGER_ROOT" \
  --score-set "qwen4=$(score_path_for_split train)" \
  --variant qwen4_local20=qwen4:20:0.5 \
  --variant qwen4_depth100=qwen4:100:0.5 \
  --classify-local20-variant qwen4_local20 \
  --classify-depth-variant qwen4_depth100 \
  --candidate-depth 100 \
  --max-queries-per-surface "$TRAIN_MAX_QUERIES_PER_SURFACE"

for split in validation test; do
  echo "[ledger:${split}] $(date -Is)"
  run_cpu_python scripts/build_rankstage_l2_skill_ledger.py \
    --manifest "$MANIFEST" \
    --label "${RUN_NAME}_${split}_qwen4" \
    --split "$split" \
    --output-root "$LEDGER_ROOT" \
    --score-set "qwen4=$(score_path_for_split "$split")" \
    --variant qwen4_local20=qwen4:20:0.5 \
    --variant qwen4_depth100=qwen4:100:0.5 \
    --classify-local20-variant qwen4_local20 \
    --classify-depth-variant qwen4_depth100 \
    --package-candidates "$(package_path_for_split "$split")" \
    --candidate-depth 100
done

TRAIN_LEDGER="${LEDGER_ROOT}/${RUN_NAME}_train_qwen4_query_ledger.csv"
VALIDATION_LEDGER="${LEDGER_ROOT}/${RUN_NAME}_validation_qwen4_query_ledger.csv"
TEST_LEDGER="${LEDGER_ROOT}/${RUN_NAME}_test_qwen4_query_ledger.csv"

echo "[train-action-policy] $(date -Is)"
run_cpu_python scripts/train_rankstage_l2_action_policy_smoke.py \
  --train-ledger "$TRAIN_LEDGER" \
  --eval-ledger "$VALIDATION_LEDGER" \
  --eval-ledger "$TEST_LEDGER" \
  --output-root "$POLICY_ROOT" \
  --label "${RUN_NAME}_policy" \
  --train-label counterfactual_action_label \
  --eval-label counterfactual=counterfactual_action_label \
  --eval-label p14_package=package_action \
  --risk-variant qwen4_depth100 \
  --epochs "${POLICY_EPOCHS:-2500}" \
  --learning-rate "${POLICY_LR:-0.05}" \
  --l2 "${POLICY_L2:-0.0001}" \
  --false-depth100-penalty "${FALSE_DEPTH100_PENALTY:-2.0}" \
  --seed "${POLICY_SEED:-42}"

for split in validation test; do
  LEDGER_STEM="${RUN_NAME}_${split}_qwen4_query_ledger"
  PREDICTIONS="${POLICY_ROOT}/${RUN_NAME}_policy_${LEDGER_STEM}_predictions.csv"
  CASCADE_ROOT="${OUTPUT_ROOT}/${split}/learned_cascade"
  PACKAGE_ROOT="${OUTPUT_ROOT}/${split}/candidate_roots"
  MANIFEST_ROOT="${OUTPUT_ROOT}/${split}/manifest"
  EVAL_ROOT="${OUTPUT_ROOT}/${split}/eval"
  CASCADE_LABEL="${RUN_NAME}_${split}_learned_policy"
  MANIFEST_NAME="rankstage_l2_s19_${split}_learned_policy_manifest.json"

  echo "[apply-learned-policy:${split}] $(date -Is)"
  run_cpu_python scripts/apply_rankstage_l2_learned_policy_cascade.py \
    --manifest "$MANIFEST" \
    --primary-candidate-scores "$(primary_score_for_split "$split")" \
    --fallback-candidate-scores "$(fallback_score_for_split "$split")" \
    --policy-predictions "$PREDICTIONS" \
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
python3 - "$OUTPUT_ROOT" "$RUN_NAME" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
run_name = sys.argv[2]
policy_summary = root / 'policy' / f'{run_name}_policy_summary.json'
payload = {
    'run_name': run_name,
    'output_root': str(root),
    'policy_summary': str(policy_summary),
    'splits': {},
}
for split in ('validation', 'test'):
    cascade_label = f'{run_name}_{split}_learned_policy'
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
summary_path = root / f'{run_name}_s19c_summary.json'
report_path = root / f'{run_name}_s19c_report.zh.md'
payload['outputs'] = {'summary': str(summary_path), 'report': str(report_path)}
summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
lines = [
    f'# RankStage-L2 S19c Action Policy Smoke: {run_name}',
    '',
    f'- output_root: `{root}`',
    f'- policy_summary: `{policy_summary}`',
    '',
    '| split | queries | depth100 | local20 | fallback | delta ndcg@20 | delta hit@20 | lost hit@20 | contract | metric match |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---|---|',
]
for split, row in payload['splits'].items():
    fallback = row['action_b800_gate_fallback'] + row['action_b800_missing_score']
    lines.append(
        '| {} | {} | {} | {} | {} | {:+.6f} | {:+.6f} | {} | {} | {} |'.format(
            split,
            row['query_count'],
            row['action_depth100'],
            row['action_local20'],
            fallback,
            row['delta_ndcg@20'],
            row['delta_hit@20'],
            row['lost_hit@20'],
            row['contract_pass'],
            row['metric_match'],
        )
    )
report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps(payload['outputs'], ensure_ascii=False, sort_keys=True))
PY

echo "[gpu0 after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
echo "[summary] ${OUTPUT_ROOT}/${RUN_NAME}_s19c_summary.json"
echo "[report] ${OUTPUT_ROOT}/${RUN_NAME}_s19c_report.zh.md"
echo "[done] $(date -Is)"
