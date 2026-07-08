#!/usr/bin/env bash
set -euo pipefail

RUN_NAME=${RUN_NAME:-qwen4_phase0_skill_ledger_$(date -u +%Y%m%dT%H%M%SZ)}
LOG_PATH=${LOG_PATH:-/home/huoju/leask/logs/rankstage_l2_phase0_${RUN_NAME}.log}
ENABLE_SELF_LOG=${ENABLE_SELF_LOG:-1}

if [[ "$ENABLE_SELF_LOG" == "1" && "${RANKSTAGE_L2_SELF_LOG:-0}" != "1" ]]; then
  mkdir -p "$(dirname "$LOG_PATH")"
  export RANKSTAGE_L2_SELF_LOG=1
  exec > >(tee -a "$LOG_PATH") 2>&1
fi

MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l2-phase0-skill-ledger-v1/${RUN_NAME}}
TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}
SPLITS=${SPLITS:-"validation test"}

QWEN4_VALIDATION_SCORE=${QWEN4_VALIDATION_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/score/qwen4_base_nofinetune_p12_depth_sweep_top100_validation_qall_smoke.scores.jsonl}
QWEN4_TEST_SCORE=${QWEN4_TEST_SCORE:-/home/huoju/leask/runs/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/score/qwen4_base_nofinetune_p12_depth_sweep_top100_test_qall_smoke.scores.jsonl}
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

score_path_for_split() {
  case "$1" in
    validation) printf '%s\n' "$QWEN4_VALIDATION_SCORE" ;;
    test) printf '%s\n' "$QWEN4_TEST_SCORE" ;;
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

echo "[start] $(date -Is)"
echo "[run_name] ${RUN_NAME}"
echo "[output_root] ${OUTPUT_ROOT}"
echo "[log_path] ${LOG_PATH}"
echo "[gpu_policy] no GPU compute for ledger join; downstream GPU work must use docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "[gpu0 before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "$OUTPUT_ROOT"

summary_paths=()
for split in $SPLITS; do
  score_path=$(score_path_for_split "$split")
  package_path=$(package_path_for_split "$split")
  label="${RUN_NAME}_${split}_qwen4"
  echo "[ledger:${split}] $(date -Is)"
  echo "[score:${split}] ${score_path}"
  echo "[package:${split}] ${package_path}"
  run_cpu_python scripts/build_rankstage_l2_skill_ledger.py \
    --manifest "$MANIFEST" \
    --label "$label" \
    --split "$split" \
    --output-root "$OUTPUT_ROOT" \
    --score-set "qwen4=${score_path}" \
    --variant qwen4_local20=qwen4:20:0.5 \
    --variant qwen4_depth50=qwen4:50:0.5 \
    --variant qwen4_depth100=qwen4:100:0.5 \
    --classify-local20-variant qwen4_local20 \
    --classify-depth-variant qwen4_depth100 \
    --package-candidates "$package_path"
  summary_paths+=("${OUTPUT_ROOT}/${label}_summary.json")
done

python3 - "$OUTPUT_ROOT" "$RUN_NAME" "${summary_paths[@]}" <<'PY'
import json
import sys
from pathlib import Path

output_root = Path(sys.argv[1])
run_name = sys.argv[2]
summary_paths = [Path(value) for value in sys.argv[3:]]
summaries = [json.loads(path.read_text(encoding='utf-8')) for path in summary_paths]
payload = {
    'run_name': run_name,
    'summaries': [str(path) for path in summary_paths],
    'splits': {
        summary['split']: {
            'coverage': summary.get('coverage', {}),
            'by_skill_class': summary.get('by_skill_class', {}),
            'by_counterfactual_action': summary.get('by_counterfactual_action', {}),
            'by_package_action': summary.get('by_package_action', {}),
            'variant_summaries': summary.get('variant_summaries', {}),
            'outputs': summary.get('outputs', {}),
        }
        for summary in summaries
    },
}
path = output_root / f'{run_name}_combined_summary.json'
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
print(json.dumps({'combined_summary': str(path)}, ensure_ascii=False, sort_keys=True))
PY

echo "[gpu0 after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[done] $(date -Is)"
echo "[output_root] ${OUTPUT_ROOT}"
