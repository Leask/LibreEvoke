#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
EMBED_SCRIPT_ROOT="${EMBED_SCRIPT_ROOT:-${REMOTE_ROOT}/q1_embed_scripts}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
RANKSTAGE_IMAGE="${RANKSTAGE_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
EMBED_IMAGE="${EMBED_IMAGE:-q1-pplx-embed:st}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s52-text-to-reordered-e2e_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s52_text_e2e_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"
SUMMARY_FILENAME="${SUMMARY_FILENAME:-s52_text_to_reordered_e2e_summary.json}"

TEXT_ROOT="${TEXT_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/text_candidate_roots_h160_clean/q1_heldout_text_candidate_root}"
TEXT_MAX_ROWS="${TEXT_MAX_ROWS:-16}"
TEXT_SUBSET_ROOT="${TEXT_SUBSET_ROOT:-${OUTPUT_ROOT}/text_subset/q1_heldout_text_subset_h160_n${TEXT_MAX_ROWS}}"
EMBEDDED_ROOT="${EMBEDDED_ROOT:-${OUTPUT_ROOT}/embedded_candidate_root/q1_heldout_pplx_subset_h160_n${TEXT_MAX_ROWS}}"
APPLY_OUTPUT="${APPLY_OUTPUT:-${OUTPUT_ROOT}/apply}"
REORDER_OUTPUT="${REORDER_OUTPUT:-${OUTPUT_ROOT}/reordered}"
LOADER_SMOKE_OUTPUT="${LOADER_SMOKE_OUTPUT:-${OUTPUT_ROOT}/loader_smoke}"
EVALUATOR_SMOKE_OUTPUT="${EVALUATOR_SMOKE_OUTPUT:-${OUTPUT_ROOT}/evaluator_smoke}"

GATE_CHECKPOINT="${GATE_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s34-s36-ood-closure-v1/ii42-rankstage-l2-s44b-hidden-gate-marginm0p0025-s25_20260708T105721Z/hidden_gate_scale0p75_checkpoint.pt}"
S31_CHECKPOINT="${S31_CHECKPOINT:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_20260707T214648Z/rankstage_l2_atom_transformer_best.pt}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

MODEL_ID="${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
DOC_BATCH="${DOC_BATCH:-24}"
QUERY_BATCH="${QUERY_BATCH:-128}"
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE:-1024}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-512}"
MAX_TEXT_CHARS="${MAX_TEXT_CHARS:-6000}"
CANDIDATE_K="${CANDIDATE_K:-20}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
GATE_THRESHOLD="${GATE_THRESHOLD:-0.15}"
SCALE="${SCALE:-0.75}"
SEED="${SEED:-43200}"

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
  "${TEXT_ROOT}/candidate_rows.jsonl" \
  "${TEXT_ROOT}/queries.jsonl" \
  "${TEXT_ROOT}/documents.jsonl" \
  "${GATE_CHECKPOINT}" \
  "${S31_CHECKPOINT}" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/build_rankstage_l2_text_candidate_root_subset.py" \
  "${REPO_ROOT}/scripts/apply_rankstage_l2_atom_hidden_gate.py" \
  "${REPO_ROOT}/scripts/export_rankstage_l2_apply_reordered_candidate_roots.py" \
  "${REPO_ROOT}/scripts/smoke_rankstage_l2_reordered_candidate_roots.py" \
  "${REPO_ROOT}/scripts/eval_rankstage_l2_atom_transformer_reranker.py" \
  "${EMBED_SCRIPT_ROOT}/research_sae_m130_st_embed_jsonl.py" \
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

mkdir -p "${OUTPUT_ROOT}" "${EMBEDDED_ROOT}" "${APPLY_OUTPUT}" "${REORDER_OUTPUT}" "${LOADER_SMOKE_OUTPUT}" "${EVALUATOR_SMOKE_OUTPUT}"
echo "==== RankStage-L2 S52 text-to-reordered e2e start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "text_root=${TEXT_ROOT}"
echo "text_max_rows=${TEXT_MAX_ROWS}"
echo "text_subset_root=${TEXT_SUBSET_ROOT}"
echo "embedded_root=${EMBEDDED_ROOT}"
echo "apply_output=${APPLY_OUTPUT}"
echo "reorder_output=${REORDER_OUTPUT}"
echo "gate_checkpoint=${GATE_CHECKPOINT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

if [[ "${FORCE}" == "1" ]]; then
  rm -rf "${TEXT_SUBSET_ROOT}" "${EMBEDDED_ROOT}" "${APPLY_OUTPUT}" "${REORDER_OUTPUT}" "${LOADER_SMOKE_OUTPUT}" "${EVALUATOR_SMOKE_OUTPUT}" "${OUTPUT_ROOT}/${SUMMARY_FILENAME}"
  mkdir -p "${OUTPUT_ROOT}" "${EMBEDDED_ROOT}" "${APPLY_OUTPUT}" "${REORDER_OUTPUT}" "${LOADER_SMOKE_OUTPUT}" "${EVALUATOR_SMOKE_OUTPUT}"
fi

echo "[stage] build text subset \$(date -Is)"
python3 "${REPO_ROOT}/scripts/build_rankstage_l2_text_candidate_root_subset.py" \\
  --input-root "${TEXT_ROOT}" \\
  --output-root "${TEXT_SUBSET_ROOT}" \\
  --max-rows "${TEXT_MAX_ROWS}" \\
  --candidate-k "${CANDIDATE_K}" \\
  --force

cp -f "${TEXT_SUBSET_ROOT}/candidate_rows.jsonl" "${EMBEDDED_ROOT}/candidate_rows.jsonl"
cp -f "${TEXT_SUBSET_ROOT}/quality_qrels.json" "${EMBEDDED_ROOT}/quality_qrels.json" 2>/dev/null || true

echo "[stage] embed subset documents/queries \$(date -Is)"
embed_container="${SESSION_NAME}_embed"
embed_container="\${embed_container//[^A-Za-z0-9_]/_}"
docker rm -f "\${embed_container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${embed_container}" \\
  --gpus "device=0" \\
  --shm-size 8g \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=0 \\
  -e HF_HOME="${REMOTE_ROOT}/hf-cache" \\
  -e HF_HUB_CACHE="${REMOTE_ROOT}/hf-cache/hub" \\
  -e TRANSFORMERS_CACHE="${REMOTE_ROOT}/hf-cache/transformers" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -w "${EMBED_SCRIPT_ROOT}" \\
  "${EMBED_IMAGE}" \\
  bash -lc '
    set -Eeuo pipefail
    python3 research_sae_m130_st_embed_jsonl.py \\
      --input "${TEXT_SUBSET_ROOT}/documents.jsonl" \\
      --output "${EMBEDDED_ROOT}/documents.jsonl" \\
      --model-id "${MODEL_ID}" \\
      --batch-size "${DOC_BATCH}" \\
      --encode-buffer-size "${ENCODE_BUFFER_SIZE}" \\
      --device cuda \\
      --trust-remote-code \\
      --max-seq-length "${MAX_SEQ_LENGTH}" \\
      --max-text-chars "${MAX_TEXT_CHARS}" \\
      --resume \\
      --progress-every 200
    python3 research_sae_m130_st_embed_jsonl.py \\
      --input "${TEXT_SUBSET_ROOT}/queries.jsonl" \\
      --output "${EMBEDDED_ROOT}/queries.jsonl" \\
      --model-id "${MODEL_ID}" \\
      --batch-size "${QUERY_BATCH}" \\
      --encode-buffer-size "${ENCODE_BUFFER_SIZE}" \\
      --device cuda \\
      --trust-remote-code \\
      --max-seq-length "${MAX_SEQ_LENGTH}" \\
      --max-text-chars "${MAX_TEXT_CHARS}" \\
      --resume \\
      --progress-every 200
  '

python3 - "${EMBEDDED_ROOT}" "${TEXT_SUBSET_ROOT}" "${MODEL_ID}" "${DOC_BATCH}" "${QUERY_BATCH}" "${MAX_SEQ_LENGTH}" "${MAX_TEXT_CHARS}" <<'PY'
import json
import pathlib
import sys
from datetime import datetime, timezone

embedded, text_subset, model_id, doc_batch, query_batch, max_seq, max_chars = sys.argv[1:]
embedded_root = pathlib.Path(embedded)
subset_root = pathlib.Path(text_subset)
manifest = json.loads((subset_root / 'manifest.json').read_text(encoding='utf-8'))
manifest.update({
    'kind': 'rankstage_l2_s52_embedded_subset_root',
    'embedding_status': 'embedded_pplx_sentence_transformer',
    'generated_at': datetime.now(timezone.utc).isoformat(),
    'embedded_root': str(embedded_root),
    'embedding': {
        'batch_size_documents': int(doc_batch),
        'batch_size_queries': int(query_batch),
        'max_seq_length': int(max_seq),
        'max_text_chars': int(max_chars),
        'model_id': model_id,
        'normalize': False,
        'runner': 'research_sae_m130_st_embed_jsonl.py',
    },
})
(embedded_root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
PY

echo "[stage] apply hidden gate \$(date -Is)"
rank_container="${SESSION_NAME}_rankstage"
rank_container="\${rank_container//[^A-Za-z0-9_]/_}"
docker rm -f "\${rank_container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${rank_container}" \\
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
  "${RANKSTAGE_IMAGE}" \\
  bash -lc '
    set -Eeuo pipefail
    python3 scripts/apply_rankstage_l2_atom_hidden_gate.py \\
      --gate-checkpoint "${GATE_CHECKPOINT}" \\
      --candidate-root "${EMBEDDED_ROOT}" \\
      --output-dir "${APPLY_OUTPUT}" \\
      --run-name "${RUN_NAME}_apply" \\
      --candidate-k "${CANDIDATE_K}" \\
      --eval-batch-size "${EVAL_BATCH_SIZE}" \\
      --scale "${SCALE}" \\
      --gate-threshold "${GATE_THRESHOLD}" \\
      --device cuda
  '

echo "[stage] export reordered candidate root \$(date -Is)"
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

echo "[stage] downstream loader/evaluator smoke \$(date -Is)"
rank_container="${SESSION_NAME}_smoke"
rank_container="\${rank_container//[^A-Za-z0-9_]/_}"
docker rm -f "\${rank_container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${rank_container}" \\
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
  "${RANKSTAGE_IMAGE}" \\
  bash -lc '
    set -Eeuo pipefail
    python3 scripts/smoke_rankstage_l2_reordered_candidate_roots.py \\
      --candidate-root "\$REORDERED_ROOT" \\
      --candidate-label text_e2e_reordered \\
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

python3 - "${OUTPUT_ROOT}" "${TEXT_SUBSET_ROOT}" "${EMBEDDED_ROOT}" "${APPLY_OUTPUT}" "${REORDER_OUTPUT}" "\${REORDERED_ROOT}" "${LOADER_SMOKE_OUTPUT}" "${EVALUATOR_SMOKE_OUTPUT}" "${SUMMARY_FILENAME}" <<'PY'
import json
import pathlib
import sys
from datetime import datetime, timezone

output_root, text_subset, embedded, apply_out, reorder_out, reordered_root, loader_out, evaluator_out = map(pathlib.Path, sys.argv[1:9])
summary_filename = sys.argv[9]
subset_manifest = json.loads((text_subset / 'manifest.json').read_text(encoding='utf-8'))
apply_summary = json.loads((apply_out / 'rankstage_l2_atom_hidden_gate_apply_summary.json').read_text(encoding='utf-8'))
reorder_summary = json.loads((reorder_out / 'rankstage_l2_reordered_candidate_roots_summary.json').read_text(encoding='utf-8'))
loader_summary = json.loads((loader_out / 'rankstage_l2_reordered_roots_loader_smoke.json').read_text(encoding='utf-8'))
evaluator_summary = json.loads((evaluator_out / 'rankstage_l2_atom_transformer_ood_eval_summary.json').read_text(encoding='utf-8'))
summary = {
    'generated_at': datetime.now(timezone.utc).isoformat(),
    'text_subset_root': str(text_subset),
    'embedded_root': str(embedded),
    'apply_output': str(apply_out),
    'reorder_output': str(reorder_out),
    'reordered_root': str(reordered_root),
    'loader_smoke_output': str(loader_out),
    'evaluator_smoke_output': str(evaluator_out),
    'rows': subset_manifest['rows'],
    'documents': subset_manifest['documents'],
    'queries': subset_manifest['queries'],
    'apply_rerank_rows': apply_summary['rerank_rows'],
    'apply_noop_rows': apply_summary['noop_rows'],
    'apply_top_changed_rows': apply_summary['top_changed_rows'],
    'apply_delta_ndcg@20_vs_m6e_atom': next(iter(apply_summary['banks'].values()))['metric_summary']['delta_ndcg@20'],
    'reordered_candidate_order_ndcg@20': reorder_summary['weighted_metrics']['reordered_candidate_order_ndcg@20'],
    'loader_weighted_ndcg@20': loader_summary['weighted_source_order_metrics']['ndcg@20'],
    'evaluator_elapsed_seconds': evaluator_summary['elapsed_seconds'],
    'outputs': {
        'summary_json': str(output_root / summary_filename),
    },
}
(output_root / summary_filename).write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + '\\n', encoding='utf-8')
print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
PY

nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "==== RankStage-L2 S52 text-to-reordered e2e done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
