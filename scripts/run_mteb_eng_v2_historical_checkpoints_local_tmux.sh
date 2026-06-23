#!/usr/bin/env bash
set -Eeuo pipefail

# Local MTEB English retrieval eval for selected historical SAE checkpoints.
#
# The run is split into a shared prepare/embedding root plus one eval root per
# checkpoint. This avoids re-embedding the same MTEB task materialization when
# comparing checkpoints.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
PYTHON="${PYTHON:-/home/huoju/venvs/te-cu13/bin/python}"
HF_HOME="${HF_HOME:-${REMOTE_ROOT}/hf_cache}"
HF_MODULES_CACHE="${HF_MODULES_CACHE:-${HF_HOME}/modules}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"

RUN_NAME="${RUN_NAME:-mteb-eng-v2-retrieval-history-p0-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/${RUN_NAME}}"

# Override TASKS with the full 10-task list when you want the complete local
# MTEB(eng, v2) retrieval matrix.
TASKS="${TASKS:-ArguAna FiQA2018 SCIDOCS TRECCOVID Touche2020Retrieval.v3}"
MODEL_ID="${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"

TOP_K="${TOP_K:-1000}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE:-2048}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE:-64}"
DOC_EMBED_BATCH_SIZE="${DOC_EMBED_BATCH_SIZE:-8}"
QUERY_EMBED_BATCH_SIZE="${QUERY_EMBED_BATCH_SIZE:-32}"
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE:-0}"
MAX_TEXT_CHARS="${MAX_TEXT_CHARS:-6000}"
EMBED_MAX_TEXT_CHARS="${EMBED_MAX_TEXT_CHARS:-6000}"
EMBEDDING_DEVICE="${EMBEDDING_DEVICE:-cuda}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda}"
FORCE_EMBED="${FORCE_EMBED:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"
FORCE_SESSION="${FORCE_SESSION:-0}"
DRY_RUN="${DRY_RUN:-0}"
MAX_EVAL_QUERIES="${MAX_EVAL_QUERIES:-0}"

if [[ -n "${LABELS_OVERRIDE:-}" ]]; then
  read -r -a LABELS <<<"${LABELS_OVERRIDE}"
else
  LABELS=(
    b2_recall020_broad_step12000
    m438a_wide_policy_ndcggap
    m150_a1_c6_dense_miss
    simple_c6
  )
fi

if [[ -n "${CHECKPOINTS_OVERRIDE:-}" ]]; then
  read -r -a CHECKPOINTS <<<"${CHECKPOINTS_OVERRIDE}"
else
  CHECKPOINTS=(
    "${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt"
    "${RUNS_ROOT}/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt"
    "${RUNS_ROOT}/bm25sae-m150-a1-c6-official-dense-miss-v1/bm25sae_stageb_best.pt"
    "${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt"
  )
fi

if [[ "${#LABELS[@]}" != "${#CHECKPOINTS[@]}" ]]; then
  echo "LABELS/CHECKPOINTS length mismatch: ${#LABELS[@]} vs ${#CHECKPOINTS[@]}" >&2
  exit 1
fi

mkdir -p \
  "${LOG_ROOT}" \
  "${OUTPUT_ROOT}" \
  "${HF_HOME}" \
  "${HF_MODULES_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${TRANSFORMERS_CACHE}"

for required_path in \
  "${PYTHON}" \
  "${REPO_ROOT}/scripts/research_sae_mteb_retrieval_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_st_embed_jsonl.py" \
  "${DIFFSAE_ROOT}/src/diffsae"
do
  if [[ ! -e "${required_path}" ]]; then
    echo "missing required path: ${required_path}" >&2
    exit 1
  fi
done

for checkpoint in "${CHECKPOINTS[@]}"; do
  if [[ ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint: ${checkpoint}" >&2
    exit 1
  fi
done

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  if [[ "${FORCE_SESSION}" != "1" ]]; then
    exit 1
  fi
fi

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src:\${PYTHONPATH:-}"
export HF_HOME="${HF_HOME}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"

REPO_ROOT="${REPO_ROOT}"
OUTPUT_ROOT="${OUTPUT_ROOT}"
PYTHON="${PYTHON}"
TASKS="${TASKS}"
MODEL_ID="${MODEL_ID}"
TOP_K="${TOP_K}"
DOC_ACTIVE_K="${DOC_ACTIVE_K}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K}"
MAX_DF_RATIO="${MAX_DF_RATIO}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE}"
DOC_EMBED_BATCH_SIZE="${DOC_EMBED_BATCH_SIZE}"
QUERY_EMBED_BATCH_SIZE="${QUERY_EMBED_BATCH_SIZE}"
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE}"
MAX_TEXT_CHARS="${MAX_TEXT_CHARS}"
EMBED_MAX_TEXT_CHARS="${EMBED_MAX_TEXT_CHARS}"
EMBEDDING_DEVICE="${EMBEDDING_DEVICE}"
EVAL_DEVICE="${EVAL_DEVICE}"
FORCE_EMBED="${FORCE_EMBED}"
FORCE_EVAL="${FORCE_EVAL}"
MAX_EVAL_QUERIES="${MAX_EVAL_QUERIES}"

LABELS=(${LABELS[*]})
CHECKPOINTS=(${CHECKPOINTS[*]})

cd "\${REPO_ROOT}"
mkdir -p "\${OUTPUT_ROOT}/_report"

echo "==== MTEB English retrieval historical checkpoints start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=\${OUTPUT_ROOT}"
echo "log_path=${LOG_PATH}"
echo "tasks=\${TASKS}"
echo "model_id=\${MODEL_ID}"
echo "hf_home=${HF_HOME}"
echo "top_k=\${TOP_K} doc_active_k=\${DOC_ACTIVE_K} query_active_k=\${QUERY_ACTIVE_K} max_df_ratio=\${MAX_DF_RATIO}"
echo "max_eval_queries=\${MAX_EVAL_QUERIES}"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"

shared_root="\${OUTPUT_ROOT}/_shared"
prepare_args=()
embed_args=()
all_requested_prepared=1
for requested_task in \${TASKS}; do
  if [[ ! -s "\${shared_root}/tasks/\${requested_task}/mteb_retrieval_prepare_summary.json" ]]; then
    all_requested_prepared=0
    break
  fi
done
if [[ "\${all_requested_prepared}" == "1" ]]; then
  echo "reuse prepared shared task roots under \${shared_root}"
  prepare_args+=(--skip-prepare)
fi
if [[ "\${FORCE_EMBED}" == "1" ]]; then
  embed_args+=(--force-embed)
fi
if [[ "\${MAX_EVAL_QUERIES}" != "0" ]]; then
  embed_args+=(--max-eval-queries "\${MAX_EVAL_QUERIES}")
fi
if [[ "\${ENCODE_BUFFER_SIZE}" != "0" ]]; then
  embed_args+=(--encode-buffer-size "\${ENCODE_BUFFER_SIZE}")
fi

echo "== \$(date -Is) prepare/embed shared root =="
"\${PYTHON}" scripts/research_sae_mteb_retrieval_eval.py \
  --work-root "\${shared_root}" \
  --tasks \${TASKS} \
  "\${prepare_args[@]}" \
  --run-embedding \
  --python "\${PYTHON}" \
  --model-id "\${MODEL_ID}" \
  --embedding-device "\${EMBEDDING_DEVICE}" \
  --doc-embed-batch-size "\${DOC_EMBED_BATCH_SIZE}" \
  --query-embed-batch-size "\${QUERY_EMBED_BATCH_SIZE}" \
  --max-text-chars "\${MAX_TEXT_CHARS}" \
  --embed-max-text-chars "\${EMBED_MAX_TEXT_CHARS}" \
  --trust-remote-code \
  "\${embed_args[@]}"

link_shared_task() {
  local shared_task="\$1"
  local target_task="\$2"
  mkdir -p "\${target_task}"
  for file_name in \
    documents.input.jsonl \
    queries.input.jsonl \
    documents.jsonl \
    queries.jsonl \
    quality_qrels.json \
    mteb_retrieval_prepare_summary.json
  do
    if [[ ! -s "\${shared_task}/\${file_name}" ]]; then
      echo "missing shared task file: \${shared_task}/\${file_name}" >&2
      return 1
    fi
    ln -sfn "\${shared_task}/\${file_name}" "\${target_task}/\${file_name}"
  done
}

include_task_dir() {
  local task_name="\$1"
  local requested
  for requested in \${TASKS}; do
    if [[ "\${task_name}" == "\${requested}" ]]; then
      return 0
    fi
  done
  return 1
}

failures=0
for index in "\${!LABELS[@]}"; do
  label="\${LABELS[\${index}]}"
  checkpoint="\${CHECKPOINTS[\${index}]}"
  run_root="\${OUTPUT_ROOT}/\${label}"
  mkdir -p "\${run_root}/tasks"
  echo "== \$(date -Is) link shared tasks for \${label} =="
  for shared_task in "\${shared_root}"/tasks/*; do
    [[ -d "\${shared_task}" ]] || continue
    task_name="\$(basename "\${shared_task}")"
    if ! include_task_dir "\${task_name}"; then
      continue
    fi
    link_shared_task "\${shared_task}" "\${run_root}/tasks/\${task_name}"
  done

  eval_args=()
  if [[ "\${FORCE_EVAL}" == "1" ]]; then
    eval_args+=(--force-eval)
  fi
  if [[ "\${MAX_EVAL_QUERIES}" != "0" ]]; then
    eval_args+=(--max-eval-queries "\${MAX_EVAL_QUERIES}")
  fi

  echo "== \$(date -Is) eval \${label} =="
  if ! "\${PYTHON}" scripts/research_sae_mteb_retrieval_eval.py \
    --work-root "\${run_root}" \
    --tasks \${TASKS} \
    --skip-prepare \
    --run-eval \
    --python "\${PYTHON}" \
    --checkpoint "\${checkpoint}" \
    --eval-device "\${EVAL_DEVICE}" \
    --top-k "\${TOP_K}" \
    --doc-active-k "\${DOC_ACTIVE_K}" \
    --query-active-k "\${QUERY_ACTIVE_K}" \
    --max-df-ratio "\${MAX_DF_RATIO}" \
    --eval-doc-batch-size "\${EVAL_DOC_BATCH_SIZE}" \
    --eval-query-batch-size "\${EVAL_QUERY_BATCH_SIZE}" \
    --bm25-cache-root "\${OUTPUT_ROOT}/_bm25_cache" \
    "\${eval_args[@]}"
  then
    echo "!! \$(date -Is) eval failed for \${label}: \${checkpoint}" >&2
    failures=\$((failures + 1))
    continue
  fi
done

echo "== \$(date -Is) collect checkpoint comparison =="
"\${PYTHON}" - "\${OUTPUT_ROOT}" "\${LABELS[@]}" <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
labels = sys.argv[2:]
rows = []
for label in labels:
    path = root / label / '_report' / 'mteb_retrieval_scores.json'
    if not path.exists():
        rows.append({'label': label, 'status': 'missing_report'})
        continue
    payload = json.loads(path.read_text(encoding='utf-8'))
    macro = payload.get('summary', {}).get('source_macro', {})
    rows.append({
        'label': label,
        'status': 'ok',
        'checkpoint': payload.get('config', {}).get('checkpoint'),
        'bm25': macro.get('bm25', {}).get('main_score'),
        'dense': macro.get('dense', {}).get('main_score'),
        'bm25_dense_score_fusion': macro.get('bm25_dense_score_fusion', {}).get('main_score'),
        'sae': macro.get('sae', {}).get('main_score'),
        'bm25_sae_score_fusion': macro.get('bm25_sae_score_fusion', {}).get('main_score'),
        'tasks': macro.get('bm25_sae_score_fusion', {}).get('tasks')
            or macro.get('sae', {}).get('tasks')
            or macro.get('dense', {}).get('tasks'),
    })

report_dir = root / '_report'
report_dir.mkdir(parents=True, exist_ok=True)
(report_dir / 'history_checkpoint_comparison.json').write_text(
    json.dumps(rows, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)

lines = [
    '# Historical Checkpoint Comparison',
    '',
    '| Checkpoint | Status | BM25+SAE | SAE | Dense | BM25+Dense | BM25 | Tasks |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
]
for row in rows:
    def fmt(value):
        return 'pending' if value is None else f'{float(value):.5f}'

    lines.append(
        f"| {row['label']} | {row['status']} | "
        f"{fmt(row.get('bm25_sae_score_fusion'))} | "
        f"{fmt(row.get('sae'))} | "
        f"{fmt(row.get('dense'))} | "
        f"{fmt(row.get('bm25_dense_score_fusion'))} | "
        f"{fmt(row.get('bm25'))} | "
        f"{row.get('tasks') or 'pending'} |"
    )
(report_dir / 'history_checkpoint_comparison.md').write_text(
    '\n'.join(lines) + '\n',
    encoding='utf-8',
)
print(json.dumps(rows, indent=2, sort_keys=True))
PY

echo "==== MTEB English retrieval historical checkpoints done \$(date -Is); failures=\${failures} ===="
exit "\${failures}"
EOF

chmod +x "${HOST_SCRIPT}"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "dry-run generated host_script=${HOST_SCRIPT}"
  exit 0
fi
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
echo "tasks=${TASKS}"
echo "labels=${LABELS[*]}"
