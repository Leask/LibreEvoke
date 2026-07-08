#!/usr/bin/env bash
set -euo pipefail

TS=${TS:-$(date -u +%Y%m%dT%H%M%SZ)}
RUN_NAME=${RUN_NAME:-qwen4_p15slice_checkpoint_formal_eval_${TS}}
LOG_PATH=${LOG_PATH:-/home/huoju/leask/logs/rankstage_l_p15_checkpoint_eval_${RUN_NAME}.log}
ENABLE_SELF_LOG=${ENABLE_SELF_LOG:-1}

if [[ "$ENABLE_SELF_LOG" == "1" && "${RANKSTAGE_L_SELF_LOG:-0}" != "1" ]]; then
  mkdir -p "$(dirname "$LOG_PATH")"
  export RANKSTAGE_L_SELF_LOG=1
  exec > >(tee -a "$LOG_PATH") 2>&1
fi

TOOLS_ROOT=${TOOLS_ROOT:-/home/huoju/leask/runs/rankstage-l-tools-v1}
IMAGE=${IMAGE:-q1-pplx-embed:st}
MODEL_PATH=${MODEL_PATH:-/home/huoju/leask/runs/rankstage-l-p15-targeted-train-v1/qwen4_p15slice_q512_last1_d12_e1_guard16_qrel4_b800p05_bf16_20260705T212047Z/checkpoint-final}
MODEL_ID=${MODEL_ID:-qwen4_p15slice_q512_last1_guard16_qrel4}
MANIFEST=${MANIFEST:-/home/huoju/leask/runs/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/huoju/leask/runs/rankstage-l-p15-checkpoint-eval-v1}

VALIDATION_RUN_NAME=${VALIDATION_RUN_NAME:-${RUN_NAME}_validation_full}
TEST_RUN_NAME=${TEST_RUN_NAME:-${RUN_NAME}_test_full}
VALIDATION_RUN_ROOT="${OUTPUT_ROOT}/${VALIDATION_RUN_NAME}"
TEST_RUN_ROOT="${OUTPUT_ROOT}/${TEST_RUN_NAME}"
PACKAGE_RUN_NAME=${PACKAGE_RUN_NAME:-${RUN_NAME}_top50safe_combo_package}
PACKAGE_ROOT="${OUTPUT_ROOT}/${PACKAGE_RUN_NAME}"
P14_SUMMARY=${P14_SUMMARY:-/home/huoju/leask/runs/rankstage-l-p14-combo-gate-v1/qwen4_base_depth100_top50safe_combo_package_v1_20260705T204833Z/p12_depth100_dense_gate_package_summary.json}
GATE=${GATE:-dense_mean_top20>=2.310690551996231 OR score_top5_original_rank_mean>=18.4}

TOP_K=${TOP_K:-100}
DEPTHS=${DEPTHS:-"20 100"}
ALPHAS=${ALPHAS:-"0.5"}
MAX_QUERIES_PER_SURFACE=${MAX_QUERIES_PER_SURFACE:-0}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_LENGTH=${MAX_LENGTH:-512}
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-sdpa}
PAD_TO_MULTIPLE_OF=${PAD_TO_MULTIPLE_OF:-8}
BOOTSTRAP_SAMPLES=${BOOTSTRAP_SAMPLES:-1000}
BOOTSTRAP_SEED=${BOOTSTRAP_SEED:-42}
DOCKER_USER=${DOCKER_USER:-$(id -u):$(id -g)}
PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

echo "[p15-checkpoint-eval] $(date -Is)"
echo "[run_name] ${RUN_NAME}"
echo "[log_path] ${LOG_PATH}"
echo "[model_path] ${MODEL_PATH}"
echo "[output_root] ${OUTPUT_ROOT}"
echo "[package_root] ${PACKAGE_ROOT}"
echo "[gate] ${GATE}"
echo "[gpu_policy] docker --gpus device=0, CUDA_VISIBLE_DEVICES=0"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "missing checkpoint directory: ${MODEL_PATH}" >&2
  exit 2
fi

echo "[gpu before]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

echo "[validation score/eval] $(date -Is)"
RUN_NAME="$VALIDATION_RUN_NAME" \
MODEL_ID="$MODEL_ID" \
MODEL_PATH="$MODEL_PATH" \
MANIFEST="$MANIFEST" \
OUTPUT_ROOT="$OUTPUT_ROOT" \
SPLIT=validation \
TOP_K="$TOP_K" \
DEPTHS="$DEPTHS" \
ALPHAS="$ALPHAS" \
MAX_QUERIES_PER_SURFACE="$MAX_QUERIES_PER_SURFACE" \
BATCH_SIZE="$BATCH_SIZE" \
MAX_LENGTH="$MAX_LENGTH" \
TORCH_DTYPE="$TORCH_DTYPE" \
ATTN_IMPLEMENTATION="$ATTN_IMPLEMENTATION" \
PAD_TO_MULTIPLE_OF="$PAD_TO_MULTIPLE_OF" \
PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" \
BOOTSTRAP_SAMPLES="$BOOTSTRAP_SAMPLES" \
BOOTSTRAP_SEED="$BOOTSTRAP_SEED" \
bash "${TOOLS_ROOT}/scripts/run_rankstage_l_p12_depth_sweep_gpu0.sh"

echo "[test score/eval] $(date -Is)"
RUN_NAME="$TEST_RUN_NAME" \
MODEL_ID="$MODEL_ID" \
MODEL_PATH="$MODEL_PATH" \
MANIFEST="$MANIFEST" \
OUTPUT_ROOT="$OUTPUT_ROOT" \
SPLIT=test \
TOP_K="$TOP_K" \
DEPTHS="$DEPTHS" \
ALPHAS="$ALPHAS" \
MAX_QUERIES_PER_SURFACE="$MAX_QUERIES_PER_SURFACE" \
BATCH_SIZE="$BATCH_SIZE" \
MAX_LENGTH="$MAX_LENGTH" \
TORCH_DTYPE="$TORCH_DTYPE" \
ATTN_IMPLEMENTATION="$ATTN_IMPLEMENTATION" \
PAD_TO_MULTIPLE_OF="$PAD_TO_MULTIPLE_OF" \
PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" \
BOOTSTRAP_SAMPLES="$BOOTSTRAP_SAMPLES" \
BOOTSTRAP_SEED="$BOOTSTRAP_SEED" \
bash "${TOOLS_ROOT}/scripts/run_rankstage_l_p12_depth_sweep_gpu0.sh"

echo "[fixed-gate package] $(date -Is)"
RUN_NAME="$PACKAGE_RUN_NAME" \
OUTPUT_ROOT="$PACKAGE_ROOT" \
MANIFEST="$MANIFEST" \
VALIDATION_RUN_ROOT="$VALIDATION_RUN_ROOT" \
TEST_RUN_ROOT="$TEST_RUN_ROOT" \
GATE="$GATE" \
RERANK_DEPTH=100 \
EXPECTED_SCORE_DEPTH=100 \
BOOTSTRAP_SAMPLES="$BOOTSTRAP_SAMPLES" \
BOOTSTRAP_SEED="$BOOTSTRAP_SEED" \
bash "${TOOLS_ROOT}/scripts/run_rankstage_l_p12_depth_gate_package_gpu0.sh"

echo "[compare-vs-p14] $(date -Is)"
python3 - "$P14_SUMMARY" "${PACKAGE_ROOT}/p12_depth100_dense_gate_package_summary.json" "${OUTPUT_ROOT}/${RUN_NAME}_p15_vs_p14_summary.json" "${OUTPUT_ROOT}/${RUN_NAME}_p15_vs_p14_report.md" <<'PY'
import json
import sys
from pathlib import Path

p14_path = Path(sys.argv[1])
p15_path = Path(sys.argv[2])
json_out = Path(sys.argv[3])
md_out = Path(sys.argv[4])

p14 = json.loads(p14_path.read_text(encoding="utf-8"))
p15 = json.loads(p15_path.read_text(encoding="utf-8"))

payload = {
    "p14_summary": str(p14_path),
    "p15_summary": str(p15_path),
    "splits": {},
}

for split in ("validation", "test"):
    old = p14["splits"][split]
    new = p15["splits"][split]
    payload["splits"][split] = {
        "p14_delta_ndcg@20": old["delta_ndcg@20"],
        "p15_delta_ndcg@20": new["delta_ndcg@20"],
        "p15_minus_p14_ndcg@20": new["delta_ndcg@20"] - old["delta_ndcg@20"],
        "p14_delta_hit@20": old["delta_hit@20"],
        "p15_delta_hit@20": new["delta_hit@20"],
        "p15_minus_p14_hit@20": new["delta_hit@20"] - old["delta_hit@20"],
        "p15_lost_hit@20": new["lost_hit@20"],
        "p15_lost_hit@50": new["lost_hit@50"],
        "p15_lost_hit@100": new["lost_hit@100"],
        "p15_contract_pass": new["contract_pass"],
        "p15_metric_match": new["metric_match"],
        "p15_depth100": new["action_depth100"],
        "p15_local20": new["action_local20"],
        "p15_missing_b800": new["action_b800_missing_score"],
    }

payload["accept_as_best_checkpoint"] = all(
    row["p15_delta_ndcg@20"] > row["p14_delta_ndcg@20"]
    and row["p15_lost_hit@20"] == 0
    and row["p15_lost_hit@50"] == 0
    and row["p15_lost_hit@100"] == 0
    and row["p15_contract_pass"]
    and row["p15_metric_match"]
    for row in payload["splits"].values()
)
json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

lines = [
    f"# RankStage-L P15 Checkpoint vs P14: {p15.get('run_name')}",
    "",
    f"- P14 summary: `{p14_path}`",
    f"- P15 summary: `{p15_path}`",
    f"- accept_as_best_checkpoint: `{payload['accept_as_best_checkpoint']}`",
    "",
    "| split | P14 ΔNDCG@20 | P15 ΔNDCG@20 | P15-P14 | P15 Δhit@20 | P15 lost hit@20/50/100 | contract |",
    "|---|---:|---:|---:|---:|---:|---|",
]
for split, row in payload["splits"].items():
    lines.append(
        "| {} | {:+.6f} | {:+.6f} | {:+.6f} | {:+.6f} | {} / {} / {} | {} |".format(
            split,
            row["p14_delta_ndcg@20"],
            row["p15_delta_ndcg@20"],
            row["p15_minus_p14_ndcg@20"],
            row["p15_delta_hit@20"],
            row["p15_lost_hit@20"],
            row["p15_lost_hit@50"],
            row["p15_lost_hit@100"],
            row["p15_contract_pass"],
        )
    )
lines.extend(["", "## Files", "", f"- summary: `{json_out}`", f"- report: `{md_out}`"])
md_out.write_text("\n".join(lines), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
PY

echo "[gpu after]"
nvidia-smi -i 0 --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "[summary] ${OUTPUT_ROOT}/${RUN_NAME}_p15_vs_p14_summary.json"
echo "[report] ${OUTPUT_ROOT}/${RUN_NAME}_p15_vs_p14_report.md"
echo "[done] $(date -Is)"
