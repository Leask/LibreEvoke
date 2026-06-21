#!/usr/bin/env bash
set -euo pipefail

SESSION="${SESSION:-ii42_m316_q1_diagnostics}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
SCRIPT_PATH="${SCRIPT_PATH:-${REPO_ROOT}/scripts/research_sae_m316_q1_diagnostics.py}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/huoju/leask/runs/ii42-rlt-sae-q1-m316-diagnostics-v1}"
if [[ -x /home/huoju/venvs/te-cu13/bin/python ]]; then
  DEFAULT_PYTHON_BIN="/home/huoju/venvs/te-cu13/bin/python"
else
  DEFAULT_PYTHON_BIN="python3"
fi
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON_BIN}}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
export PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src:${PYTHONPATH:-}"
NEW_CHECKPOINT="${NEW_CHECKPOINT:-/home/huoju/leask/runs/ii42-rlt-sae-q1-new_init-matched-b9000-clean-ce-v1/bm25sae_stageb_step9000.pt}"
OLD_CHECKPOINT="${OLD_CHECKPOINT:-/home/huoju/leask/runs/ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1/bm25sae_stageb_step9000.pt}"
CORPUS_BASE="${CORPUS_BASE:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
DEVICE="${DEVICE:-cuda}"
PROFILE_GROUPS="${PROFILE_GROUPS:-A,B,C,D}"
FORCE="${FORCE:-0}"
TOP_K="${TOP_K:-1000}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SPARSE_INDEX_BACKEND="${SPARSE_INDEX_BACKEND:-auto}"

mkdir -p "${OUTPUT_DIR}/logs"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_PATH="${OUTPUT_DIR}/logs/m316_q1_diagnostics_${RUN_ID}.log"
COMMAND_PATH="${OUTPUT_DIR}/logs/m316_q1_diagnostics_${RUN_ID}.command.txt"
MANIFEST_PATH="${OUTPUT_DIR}/logs/m316_q1_diagnostics_${RUN_ID}.manifest.json"

fail() {
  echo "[m316_tmux] ERROR: $*" >&2
  exit 1
}

[[ -f "${SCRIPT_PATH}" ]] || fail "script not found: ${SCRIPT_PATH}"
[[ -f "${NEW_CHECKPOINT}" ]] || fail "new checkpoint not found: ${NEW_CHECKPOINT}"
[[ -f "${OLD_CHECKPOINT}" ]] || fail "old checkpoint not found: ${OLD_CHECKPOINT}"
[[ -d "${CORPUS_BASE}" ]] || fail "corpus base not found: ${CORPUS_BASE}"
command -v tmux >/dev/null 2>&1 || fail "tmux not found"
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || fail "python not found: ${PYTHON_BIN}"
[[ -d "${DIFFSAE_ROOT}/src/diffsae" ]] || fail "diffsae source not found: ${DIFFSAE_ROOT}/src/diffsae"

for dataset in ${DATASETS}; do
  [[ -f "${CORPUS_BASE}/${dataset}/documents.jsonl" ]] || fail "missing documents.jsonl for ${dataset}"
  [[ -f "${CORPUS_BASE}/${dataset}/queries.jsonl" ]] || fail "missing queries.jsonl for ${dataset}"
  [[ -f "${CORPUS_BASE}/${dataset}/quality_qrels.json" ]] || fail "missing quality_qrels.json for ${dataset}"
done

if ! "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import diffsae
import torch
PY
then
  fail "${PYTHON_BIN} cannot import torch and diffsae with PYTHONPATH=${PYTHONPATH}"
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  if [[ "${FORCE}" != "1" ]]; then
    fail "tmux session already exists: ${SESSION}; set FORCE=1 to kill and replace it"
  fi
  tmux kill-session -t "${SESSION}"
fi

cmd=("${PYTHON_BIN}" "${SCRIPT_PATH}"
  --new-checkpoint "${NEW_CHECKPOINT}"
  --old-checkpoint "${OLD_CHECKPOINT}"
  --corpus-base "${CORPUS_BASE}"
  --output-dir "${OUTPUT_DIR}"
  --device "${DEVICE}"
  --profile-groups "${PROFILE_GROUPS}"
  --top-k "${TOP_K}"
  --doc-batch-size "${DOC_BATCH_SIZE}"
  --query-batch-size "${QUERY_BATCH_SIZE}"
  --sparse-index-backend "${SPARSE_INDEX_BACKEND}")

for dataset in ${DATASETS}; do
  cmd+=(--dataset "${dataset}")
done

{
  printf 'export PYTHONPATH=%q\n' "${PYTHONPATH}"
  printf '%q ' "${cmd[@]}"
  printf '\n'
} > "${COMMAND_PATH}"

"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
payload = {
    "session": "${SESSION}",
    "run_id": "${RUN_ID}",
    "repo_root": "${REPO_ROOT}",
    "host_script_path": "${SCRIPT_PATH}",
    "python_bin": "${PYTHON_BIN}",
    "pythonpath": "${PYTHONPATH}",
    "diffsae_root": "${DIFFSAE_ROOT}",
    "output_dir": "${OUTPUT_DIR}",
    "log_path": "${LOG_PATH}",
    "command_path": "${COMMAND_PATH}",
    "new_checkpoint": "${NEW_CHECKPOINT}",
    "old_checkpoint": "${OLD_CHECKPOINT}",
    "corpus_base": "${CORPUS_BASE}",
    "datasets": "${DATASETS}".split(),
    "device": "${DEVICE}",
    "profile_groups": "${PROFILE_GROUPS}",
    "force": "${FORCE}",
    "note": "Detached tmux diagnostics only; this wrapper does not start training or modify checkpoints.",
}
Path("${MANIFEST_PATH}").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY

printf -v COMMAND_STR '%q ' "${cmd[@]}"
tmux new-session -d -s "${SESSION}" -c "${REPO_ROOT}" \
  "set -euo pipefail; export PYTHONPATH='${PYTHONPATH}'; echo '[m316_tmux] started at '\"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\"; echo '[m316_tmux] command file: ${COMMAND_PATH}'; echo '[m316_tmux] output dir: ${OUTPUT_DIR}'; echo '[m316_tmux] log path: ${LOG_PATH}'; ${COMMAND_STR} 2>&1 | tee '${LOG_PATH}'"

PID="$(tmux list-panes -t "${SESSION}" -F '#{pane_pid}' | head -n 1)"

echo "[m316_tmux] started detached session: ${SESSION}"
echo "[m316_tmux] pane PID: ${PID}"
echo "[m316_tmux] output dir: ${OUTPUT_DIR}"
echo "[m316_tmux] log path: ${LOG_PATH}"
echo "[m316_tmux] command path: ${COMMAND_PATH}"
echo "[m316_tmux] manifest path: ${MANIFEST_PATH}"
echo "[m316_tmux] attach: tmux attach -t ${SESSION}"
