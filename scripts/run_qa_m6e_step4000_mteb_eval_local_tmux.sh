#!/usr/bin/env bash
set -Eeuo pipefail

# MTEB English retrieval eval for the current QA recall-best M6E step4000.
# This reuses the local MTEB(eng, v2) shared task materialization and evaluates
# the checkpoint with q192/d384 active sparse settings.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
LOCAL_ROOT="${LOCAL_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${LOCAL_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${LOCAL_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${LOCAL_ROOT}/logs}"
PYTHON="${PYTHON:-/home/huoju/venvs/te-cu13/bin/python}"

RUN_NAME="${RUN_NAME:-mteb-eng-v2-retrieval-qa-m6e-step4000-q192d384-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

REMOTE_CHECKPOINT="${REMOTE_CHECKPOINT:-${REMOTE_ROOT}/runs/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
LOCAL_CHECKPOINT="${LOCAL_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
SHARED_ROOT="${SHARED_ROOT:-${RUNS_ROOT}/mteb-eng-v2-retrieval-history-p0-v1/_shared}"
BASELINE_JSON="${BASELINE_JSON:-${RUNS_ROOT}/mteb-eng-v2-retrieval-history-p0-v1/simple_c6/_report/mteb_retrieval_scores.json}"

TASKS="${TASKS:-ArguAna CQADupstackGamingRetrieval CQADupstackUnixRetrieval ClimateFEVERHardNegatives FEVERHardNegatives FiQA2018 HotpotQAHardNegatives SCIDOCS TRECCOVID Touche2020Retrieval.v3}"
LABEL="${LABEL:-m6e_step4000_q192d384}"

TOP_K="${TOP_K:-1000}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-384}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-192}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE:-2048}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE:-64}"
EVAL_DEVICE="${EVAL_DEVICE:-cuda}"
FORCE_EVAL="${FORCE_EVAL:-0}"
FORCE_SESSION="${FORCE_SESSION:-0}"
DRY_RUN="${DRY_RUN:-0}"
MAX_EVAL_QUERIES="${MAX_EVAL_QUERIES:-0}"

mkdir -p \
  "${LOG_ROOT}" \
  "${OUTPUT_ROOT}" \
  "$(dirname "${LOCAL_CHECKPOINT}")"

for required_path in \
  "${PYTHON}" \
  "${REPO_ROOT}/scripts/research_sae_mteb_retrieval_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_mteb_hit_recall_report.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${DIFFSAE_ROOT}/src/diffsae" \
  "${SHARED_ROOT}/tasks"
do
  if [[ ! -e "${required_path}" ]]; then
    echo "missing required path: ${required_path}" >&2
    exit 1
  fi
done

if [[ ! -s "${LOCAL_CHECKPOINT}" ]]; then
  echo "local checkpoint missing; copying from ${REMOTE_HOST}:${REMOTE_CHECKPOINT}" >&2
  tmp_checkpoint="${LOCAL_CHECKPOINT}.tmp.$$"
  scp -p "${REMOTE_HOST}:${REMOTE_CHECKPOINT}" "${tmp_checkpoint}"
  mv "${tmp_checkpoint}" "${LOCAL_CHECKPOINT}"
fi

if [[ ! -s "${LOCAL_CHECKPOINT}" ]]; then
  echo "missing checkpoint after copy: ${LOCAL_CHECKPOINT}" >&2
  exit 1
fi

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

REPO_ROOT="${REPO_ROOT}"
OUTPUT_ROOT="${OUTPUT_ROOT}"
RUN_ROOT="${OUTPUT_ROOT}/${LABEL}"
SHARED_ROOT="${SHARED_ROOT}"
BASELINE_JSON="${BASELINE_JSON}"
PYTHON="${PYTHON}"
TASKS="${TASKS}"
LABEL="${LABEL}"
CHECKPOINT="${LOCAL_CHECKPOINT}"
TOP_K="${TOP_K}"
DOC_ACTIVE_K="${DOC_ACTIVE_K}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K}"
MAX_DF_RATIO="${MAX_DF_RATIO}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE}"
EVAL_DEVICE="${EVAL_DEVICE}"
FORCE_EVAL="${FORCE_EVAL}"
MAX_EVAL_QUERIES="${MAX_EVAL_QUERIES}"

cd "\${REPO_ROOT}"
mkdir -p "\${RUN_ROOT}/tasks" "\${OUTPUT_ROOT}/_report" "\${OUTPUT_ROOT}/_bm25_cache"

echo "==== QA M6E step4000 MTEB eval start \$(date -Is) ===="
echo "output_root=\${OUTPUT_ROOT}"
echo "run_root=\${RUN_ROOT}"
echo "checkpoint=\${CHECKPOINT}"
echo "shared_root=\${SHARED_ROOT}"
echo "tasks=\${TASKS}"
echo "top_k=\${TOP_K} query_active_k=\${QUERY_ACTIVE_K} doc_active_k=\${DOC_ACTIVE_K} max_df_ratio=\${MAX_DF_RATIO}"
echo "eval_device=\${EVAL_DEVICE}"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"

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

link_shared_task() {
  local shared_task="\$1"
  local target_task="\$2"
  mkdir -p "\${target_task}"
  for file_name in \\
    documents.input.jsonl \\
    queries.input.jsonl \\
    documents.jsonl \\
    queries.jsonl \\
    quality_qrels.json \\
    mteb_retrieval_prepare_summary.json
  do
    if [[ ! -s "\${shared_task}/\${file_name}" ]]; then
      echo "missing shared task file: \${shared_task}/\${file_name}" >&2
      return 1
    fi
    ln -sfn "\${shared_task}/\${file_name}" "\${target_task}/\${file_name}"
  done
}

echo "== \$(date -Is) link shared MTEB tasks =="
for shared_task in "\${SHARED_ROOT}"/tasks/*; do
  [[ -d "\${shared_task}" ]] || continue
  task_name="\$(basename "\${shared_task}")"
  if ! include_task_dir "\${task_name}"; then
    continue
  fi
  link_shared_task "\${shared_task}" "\${RUN_ROOT}/tasks/\${task_name}"
done

eval_args=()
if [[ "\${FORCE_EVAL}" == "1" ]]; then
  eval_args+=(--force-eval)
fi
if [[ "\${MAX_EVAL_QUERIES}" != "0" ]]; then
  eval_args+=(--max-eval-queries "\${MAX_EVAL_QUERIES}")
fi

echo "== \$(date -Is) eval \${LABEL} =="
"\${PYTHON}" scripts/research_sae_mteb_retrieval_eval.py \\
  --work-root "\${RUN_ROOT}" \\
  --tasks \${TASKS} \\
  --skip-prepare \\
  --run-eval \\
  --python "\${PYTHON}" \\
  --checkpoint "\${CHECKPOINT}" \\
  --eval-device "\${EVAL_DEVICE}" \\
  --top-k "\${TOP_K}" \\
  --doc-active-k "\${DOC_ACTIVE_K}" \\
  --query-active-k "\${QUERY_ACTIVE_K}" \\
  --max-df-ratio "\${MAX_DF_RATIO}" \\
  --eval-doc-batch-size "\${EVAL_DOC_BATCH_SIZE}" \\
  --eval-query-batch-size "\${EVAL_QUERY_BATCH_SIZE}" \\
  --bm25-cache-root "\${OUTPUT_ROOT}/_bm25_cache" \\
  "\${eval_args[@]}"

echo "== \$(date -Is) render hit/recall-first report =="
baseline_args=()
if [[ -s "\${BASELINE_JSON}" ]]; then
  baseline_args+=(--baseline-json "\${BASELINE_JSON}")
fi
"\${PYTHON}" scripts/research_sae_mteb_hit_recall_report.py \\
  --input-json "\${RUN_ROOT}/_report/mteb_retrieval_scores.json" \\
  --output-json "\${OUTPUT_ROOT}/_report/m6e_step4000_mteb_hit_recall_summary.json" \\
  --output-md "\${OUTPUT_ROOT}/_report/m6e_step4000_mteb_hit_recall_summary.md" \\
  --title "QA M6E Step4000 MTEB Hit/Recall Summary" \\
  --primary-source bm25_sae_score_fusion \\
  "\${baseline_args[@]}"

echo "==== QA M6E step4000 MTEB eval complete \$(date -Is) ===="
echo "scores=\${RUN_ROOT}/_report/mteb_retrieval_scores.json"
echo "report=\${OUTPUT_ROOT}/_report/m6e_step4000_mteb_hit_recall_summary.md"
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
echo "checkpoint=${LOCAL_CHECKPOINT}"
echo "tasks=${TASKS}"
