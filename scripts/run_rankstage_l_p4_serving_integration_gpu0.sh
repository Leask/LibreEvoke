#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-qwen06_last2_qps256_d24_e1_guard12_qrel3_tlow_b800p05_float32_20260704T192717Z}
MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
LOCAL20_ROOT=${LOCAL20_ROOT:-/home/huoju/leask/runs/rankstage-l-p4-local20-candidate-v1/${RUN_NAME}/top20_local20_negative_log_rank_a3.0}
SERVING_ROOT=${SERVING_ROOT:-${LOCAL20_ROOT}/serving_wrapper_v1}
OUTPUT_ROOT=${OUTPUT_ROOT:-${LOCAL20_ROOT}/integration_smoke_v1}
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}
SPLITS=${SPLITS:-"validation test"}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}

VALIDATION_SERVING_ROWS=${VALIDATION_SERVING_ROWS:-${SERVING_ROOT}/validation/qwen06_qps256_top20_local20_serving_validation_v1_candidate_rows.jsonl}
TEST_SERVING_ROWS=${TEST_SERVING_ROWS:-${SERVING_ROOT}/test/qwen06_qps256_top20_local20_serving_test_v1_candidate_rows.jsonl}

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
echo "[run] ${RUN_NAME}"
echo "[manifest] ${MANIFEST}"
echo "[serving_root] ${SERVING_ROOT}"
echo "[output_root] ${OUTPUT_ROOT}"
echo "[gpu0 check]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader || true

for SPLIT in $SPLITS; do
  case "$SPLIT" in
    validation)
      SERVING_ROWS="$VALIDATION_SERVING_ROWS"
      ;;
    test)
      SERVING_ROWS="$TEST_SERVING_ROWS"
      ;;
    *)
      echo "unsupported split: $SPLIT" >&2
      exit 2
      ;;
  esac

  SPLIT_ROOT="${OUTPUT_ROOT}/${SPLIT}"
  CANDIDATE_ROOT="${SPLIT_ROOT}/candidate_roots"
  MANIFEST_ROOT="${SPLIT_ROOT}/manifest"
  EVAL_ROOT="${SPLIT_ROOT}/eval"
  LABEL="qwen06_qps256_top20_local20_serving_${SPLIT}_integration_v1"
  MANIFEST_NAME="rankstage_l_serving_${SPLIT}_manifest.json"

  mkdir -p "$CANDIDATE_ROOT" "$MANIFEST_ROOT" "$EVAL_ROOT"

  echo "[package:${SPLIT}] $(date -Is)"
  run_cpu_python scripts/package_rankstage_l_serving_root.py \
    --manifest "$MANIFEST" \
    --serving-candidate-rows "$SERVING_ROWS" \
    --output-root "$CANDIDATE_ROOT" \
    --split "$SPLIT" \
    --label "$LABEL" \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --bootstrap-seed "$BOOTSTRAP_SEED"

  echo "[manifest:${SPLIT}] $(date -Is)"
  run_cpu_python scripts/build_rankstage_l_manifest.py \
    --output-root "$MANIFEST_ROOT" \
    --manifest-name "$MANIFEST_NAME" \
    --surface-root "mix_dev_fullold=${CANDIDATE_ROOT}/mix_dev_fullold" \
    --surface-root "qa_heldout=${CANDIDATE_ROOT}/qa_heldout"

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

package_path = Path(sys.argv[1])
eval_path = Path(sys.argv[2])
output_path = Path(sys.argv[3])
package = json.loads(package_path.read_text(encoding="utf-8"))
eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))
diffs = {}
for key, package_value in package["metrics"].items():
    eval_value = eval_summary["metrics"].get(key)
    delta = abs(float(package_value) - float(eval_value))
    if delta > 1.0e-12:
        diffs[key] = {"package": package_value, "eval": eval_value, "abs_diff": delta}
payload = {
    "package_summary": str(package_path),
    "eval_summary": str(eval_path),
    "metric_match": not diffs,
    "diffs": diffs,
}
output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, sort_keys=True))
if diffs:
    raise SystemExit(1)
' \
    "${CANDIDATE_ROOT}/${LABEL}_package_summary.json" \
    "${EVAL_ROOT}/${LABEL}_manifest_eval_summary.json" \
    "${SPLIT_ROOT}/${LABEL}_metric_check.json"
done

echo "[done] $(date -Is)"
