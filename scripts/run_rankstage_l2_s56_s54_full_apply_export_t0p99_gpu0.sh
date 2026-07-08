#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s56-s54-full-apply-export-t0p99_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s56_t0p99_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

S54_EMBEDDED_ROOT="${S54_EMBEDDED_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s54-text-to-reordered-e2e-full_20260708T132609Z/embedded_candidate_root/q1_heldout_pplx_subset_h160_full}"
GATE_CHECKPOINT="${GATE_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s44b-hidden-gate-marginm0p0025-s25_20260708T105721Z/hidden_gate_scale0p75_checkpoint.pt}"
S31_CHECKPOINT="${S31_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

APPLY_OUTPUT="${APPLY_OUTPUT:-${OUTPUT_ROOT}/apply}"
REORDER_OUTPUT="${REORDER_OUTPUT:-${OUTPUT_ROOT}/reordered}"
LOADER_SMOKE_OUTPUT="${LOADER_SMOKE_OUTPUT:-${OUTPUT_ROOT}/loader_smoke}"
EVALUATOR_SMOKE_OUTPUT="${EVALUATOR_SMOKE_OUTPUT:-${OUTPUT_ROOT}/evaluator_smoke}"
SUMMARY_FILENAME="${SUMMARY_FILENAME:-s56_s54_full_apply_export_t0p99_summary.json}"

CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
MAX_ROWS="${MAX_ROWS:-0}"
GATE_THRESHOLD="${GATE_THRESHOLD:-0.99}"
SCALE="${SCALE:-0.75}"
SEED="${SEED:-43250}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/${SUMMARY_FILENAME}" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/${SUMMARY_FILENAME}" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${S54_EMBEDDED_ROOT}/candidate_rows.jsonl" \
  "${S54_EMBEDDED_ROOT}/queries.jsonl" \
  "${S54_EMBEDDED_ROOT}/documents.jsonl" \
  "${GATE_CHECKPOINT}" \
  "${S31_CHECKPOINT}" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/apply_rankstage_l2_atom_hidden_gate.py" \
  "${REPO_ROOT}/scripts/export_rankstage_l2_apply_reordered_candidate_roots.py" \
  "${REPO_ROOT}/scripts/smoke_rankstage_l2_reordered_candidate_roots.py" \
  "${REPO_ROOT}/scripts/eval_rankstage_l2_atom_transformer_reranker.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

mkdir -p "${OUTPUT_ROOT}" "${APPLY_OUTPUT}" "${REORDER_OUTPUT}" "${LOADER_SMOKE_OUTPUT}" "${EVALUATOR_SMOKE_OUTPUT}"
echo "==== RankStage-L2 S56 S54 full apply/export threshold=0.99 start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "candidate_root=${S54_EMBEDDED_ROOT}"
echo "gate_checkpoint=${GATE_CHECKPOINT}"
echo "gate_threshold=${GATE_THRESHOLD}"
echo "scale=${SCALE}"
echo "max_rows=${MAX_ROWS}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

if [[ "${FORCE}" == "1" ]]; then
  rm -rf "${APPLY_OUTPUT}" "${REORDER_OUTPUT}" "${LOADER_SMOKE_OUTPUT}" "${EVALUATOR_SMOKE_OUTPUT}" "${OUTPUT_ROOT}/${SUMMARY_FILENAME}"
  mkdir -p "${OUTPUT_ROOT}" "${APPLY_OUTPUT}" "${REORDER_OUTPUT}" "${LOADER_SMOKE_OUTPUT}" "${EVALUATOR_SMOKE_OUTPUT}"
fi

container="${SESSION_NAME}_apply"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${container}" \\
  --gpus "device=0" \\
  --shm-size 8g \\
  --ipc=host \\
  --ulimit memlock=-1 \\
  --ulimit stack=67108864 \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=0 \\
  -e PYTHONUNBUFFERED=1 \\
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -w "${REPO_ROOT}" \\
  "${IMAGE}" \\
  python3 scripts/apply_rankstage_l2_atom_hidden_gate.py \\
    --gate-checkpoint "${GATE_CHECKPOINT}" \\
    --candidate-root "${S54_EMBEDDED_ROOT}" \\
    --output-dir "${APPLY_OUTPUT}" \\
    --run-name "${RUN_NAME}_apply" \\
    --candidate-k "${CANDIDATE_K}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --max-rows "${MAX_ROWS}" \\
    --scale "${SCALE}" \\
    --gate-threshold "${GATE_THRESHOLD}" \\
    --device cuda

python3 "${REPO_ROOT}/scripts/export_rankstage_l2_apply_reordered_candidate_roots.py" \\
  --apply-rows "${APPLY_OUTPUT}/rankstage_l2_atom_hidden_gate_apply_rows.jsonl" \\
  --output-root "${REORDER_OUTPUT}" \\
  --run-name "${RUN_NAME}_reordered" \\
  --sidecar-mode symlink \\
  --force

REORDERED_ROOT="\$(find "${REORDER_OUTPUT}/candidate_roots" -mindepth 1 -maxdepth 1 -type d | sort | head -1)"
if [[ -z "\${REORDERED_ROOT}" || ! -s "\${REORDERED_ROOT}/candidate_rows.jsonl" ]]; then
  echo "missing reordered root under ${REORDER_OUTPUT}/candidate_roots" >&2
  exit 1
fi
echo "reordered_root=\${REORDERED_ROOT}"

container="${SESSION_NAME}_smoke"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${container}" \\
  --gpus "device=0" \\
  --shm-size 8g \\
  --ipc=host \\
  --ulimit memlock=-1 \\
  --ulimit stack=67108864 \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=0 \\
  -e PYTHONUNBUFFERED=1 \\
  -e REORDERED_ROOT="\${REORDERED_ROOT}" \\
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -w "${REPO_ROOT}" \\
  "${IMAGE}" \\
  bash -lc '
    set -Eeuo pipefail
    python3 scripts/smoke_rankstage_l2_reordered_candidate_roots.py \\
      --candidate-root "\$REORDERED_ROOT" \\
      --candidate-label s54_full_t0p99_reordered \\
      --output-dir "${LOADER_SMOKE_OUTPUT}" \\
      --run-name "${RUN_NAME}_loader_smoke" \\
      --candidate-k "${CANDIDATE_K}" \\
      --max-rows 0 \\
      --seed "${SEED}"
    python3 scripts/eval_rankstage_l2_atom_transformer_reranker.py \\
      --head-checkpoint "${S31_CHECKPOINT}" \\
      --init-checkpoint "${INIT_CHECKPOINT}" \\
      --candidate-root "\$REORDERED_ROOT" \\
      --output-dir "${EVALUATOR_SMOKE_OUTPUT}" \\
      --run-name "${RUN_NAME}_evaluator_smoke" \\
      --candidate-k "${CANDIDATE_K}" \\
      --eval-batch-size "${EVAL_BATCH_SIZE}" \\
      --max-rows 0 \\
      --baseline-label original \\
      --scalar-ablation bm25 \\
      --delta-scale-override "${SCALE}" \\
      --bootstrap-samples 0 \\
      --seed "${SEED}" \\
      --device cuda
  '

python3 - "${OUTPUT_ROOT}" "${APPLY_OUTPUT}" "${REORDER_OUTPUT}" "\${REORDERED_ROOT}" "${LOADER_SMOKE_OUTPUT}" "${EVALUATOR_SMOKE_OUTPUT}" "${SUMMARY_FILENAME}" <<'PY'
import json
import pathlib
import sys
from datetime import datetime, timezone

output_root, apply_out, reorder_out, reordered_root, loader_out, evaluator_out = map(pathlib.Path, sys.argv[1:7])
summary_filename = sys.argv[7]
apply_summary = json.loads((apply_out / 'rankstage_l2_atom_hidden_gate_apply_summary.json').read_text(encoding='utf-8'))
reorder_summary = json.loads((reorder_out / 'rankstage_l2_reordered_candidate_roots_summary.json').read_text(encoding='utf-8'))
loader_summary = json.loads((loader_out / 'rankstage_l2_reordered_roots_loader_smoke.json').read_text(encoding='utf-8'))
evaluator_summary = json.loads((evaluator_out / 'rankstage_l2_atom_transformer_ood_eval_summary.json').read_text(encoding='utf-8'))
bank = next(iter(apply_summary['banks'].values()))
summary = {
    'generated_at': datetime.now(timezone.utc).isoformat(),
    'apply_output': str(apply_out),
    'reorder_output': str(reorder_out),
    'reordered_root': str(reordered_root),
    'loader_smoke_output': str(loader_out),
    'evaluator_smoke_output': str(evaluator_out),
    'rows': apply_summary['row_count'],
    'apply_rerank_rows': apply_summary['rerank_rows'],
    'apply_noop_rows': apply_summary['noop_rows'],
    'apply_top_changed_rows': apply_summary['top_changed_rows'],
    'apply_delta_ndcg@20_vs_m6e_atom': bank['metric_summary']['delta_ndcg@20'],
    'apply_delta_mrr@20_vs_m6e_atom': bank['metrics']['all']['deltas_vs_m6e_atom']['selected']['mrr@20'],
    'baseline_m6e_atom_ndcg@20': bank['metric_summary']['baseline_ndcg@20'],
    'selected_ndcg@20': bank['metric_summary']['selected_ndcg@20'],
    'reordered_candidate_order_ndcg@20': reorder_summary['weighted_metrics']['reordered_candidate_order_ndcg@20'],
    'loader_weighted_ndcg@20': loader_summary['weighted_source_order_metrics']['ndcg@20'],
    'loader_weighted_mrr@20': loader_summary['weighted_source_order_metrics']['mrr@20'],
    'evaluator_elapsed_seconds': evaluator_summary['elapsed_seconds'],
    'outputs': {
        'summary_json': str(output_root / summary_filename),
    },
}
(output_root / summary_filename).write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
PY

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 S56 S54 full apply/export threshold=0.99 done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
