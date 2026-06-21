#!/usr/bin/env bash
set -euo pipefail

SESSION="${SESSION:-ii42_m325_eval_audit}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/huoju/leask/runs/ii42-rlt-sae-q1-m325-eval-bias-audit-v1}"
RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
if [[ -x /home/huoju/venvs/te-cu13/bin/python ]]; then
  DEFAULT_PYTHON_BIN="/home/huoju/venvs/te-cu13/bin/python"
else
  DEFAULT_PYTHON_BIN="python3"
fi
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON_BIN}}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
export PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src:${PYTHONPATH:-}"

M316_SCRIPT="${M316_SCRIPT:-${REPO_ROOT}/scripts/research_sae_m316_q1_diagnostics.py}"
SUMMARY_SCRIPT="${SUMMARY_SCRIPT:-${REPO_ROOT}/scripts/research_sae_m325_eval_bias_audit.py}"
OLD_CHECKPOINT="${OLD_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1/bm25sae_stageb_step9000.pt}"
CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
DEVICE="${DEVICE:-cuda}"
TOP_K="${TOP_K:-1000}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SPARSE_INDEX_BACKEND="${SPARSE_INDEX_BACKEND:-auto}"
FORCE="${FORCE:-0}"

CURRENT_NEW_CHECKPOINT="${CURRENT_NEW_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-new_init-matched-b9000-clean-ce-v1/bm25sae_stageb_step9000.pt}"
A6_CHECKPOINT="${A6_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m321-a6-0p50-oldlike-exposure-stagea-v1/bm25sae_stagea_best.pt}"
A11_LATEST_CHECKPOINT="${A11_LATEST_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m323-a11-oldteacher-a6p50-stagea-v1/bm25sae_stagea_latest.pt}"
A11_BEST_CHECKPOINT="${A11_BEST_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m323-a11-oldteacher-a6p50-stagea-v1/bm25sae_stagea_best.pt}"
R4_LATEST_CHECKPOINT="${R4_LATEST_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m324-r4-oldteacher-firstpos-a6p50-stagea-v1/bm25sae_stagea_latest.pt}"
R4_BEST_CHECKPOINT="${R4_BEST_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m324-r4-oldteacher-firstpos-a6p50-stagea-v1/bm25sae_stagea_best.pt}"

mkdir -p "${OUTPUT_DIR}/logs"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_PATH="${OUTPUT_DIR}/logs/m325_eval_audit_${RUN_ID}.log"
COMMAND_PATH="${OUTPUT_DIR}/logs/m325_eval_audit_${RUN_ID}.command.txt"
MANIFEST_PATH="${OUTPUT_DIR}/logs/m325_eval_audit_${RUN_ID}.manifest.json"

fail() {
  echo "[m325_eval_audit] ERROR: $*" >&2
  exit 1
}

[[ -f "${M316_SCRIPT}" ]] || fail "missing M316 script: ${M316_SCRIPT}"
[[ -f "${SUMMARY_SCRIPT}" ]] || fail "missing summary script: ${SUMMARY_SCRIPT}"
[[ -f "${OLD_CHECKPOINT}" ]] || fail "missing old checkpoint: ${OLD_CHECKPOINT}"
[[ -f "${CURRENT_NEW_CHECKPOINT}" ]] || fail "missing current new checkpoint: ${CURRENT_NEW_CHECKPOINT}"
[[ -f "${A6_CHECKPOINT}" ]] || fail "missing A6 checkpoint: ${A6_CHECKPOINT}"
[[ -f "${A11_LATEST_CHECKPOINT}" ]] || fail "missing A11 latest checkpoint: ${A11_LATEST_CHECKPOINT}"
[[ -f "${A11_BEST_CHECKPOINT}" ]] || fail "missing A11 best checkpoint: ${A11_BEST_CHECKPOINT}"
[[ -f "${R4_LATEST_CHECKPOINT}" ]] || fail "missing R4 latest checkpoint: ${R4_LATEST_CHECKPOINT}"
[[ -f "${R4_BEST_CHECKPOINT}" ]] || fail "missing R4 best checkpoint: ${R4_BEST_CHECKPOINT}"
[[ -d "${CORPUS_BASE}" ]] || fail "missing corpus base: ${CORPUS_BASE}"
command -v tmux >/dev/null 2>&1 || fail "tmux not found"
command -v "${PYTHON_BIN}" >/dev/null 2>&1 || fail "python not found: ${PYTHON_BIN}"
[[ -d "${DIFFSAE_ROOT}/src/diffsae" ]] || fail "missing diffsae source: ${DIFFSAE_ROOT}/src/diffsae"

for dataset in ${DATASETS}; do
  [[ -f "${CORPUS_BASE}/${dataset}/documents.jsonl" ]] || fail "missing documents for ${dataset}"
  [[ -f "${CORPUS_BASE}/${dataset}/queries.jsonl" ]] || fail "missing queries for ${dataset}"
  [[ -f "${CORPUS_BASE}/${dataset}/quality_qrels.json" ]] || fail "missing qrels for ${dataset}"
done

if ! "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import diffsae
import torch
PY
then
  fail "${PYTHON_BIN} cannot import torch/diffsae"
fi

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  if [[ "${FORCE}" != "1" ]]; then
    fail "tmux session exists: ${SESSION}; set FORCE=1 to replace"
  fi
  tmux kill-session -t "${SESSION}"
fi

m316_cmd() {
  local name="$1"
  local checkpoint="$2"
  local groups="$3"
  local max_df="$4"
  shift 4
  local out="${OUTPUT_DIR}/${name}"
  local cmd=("${PYTHON_BIN}" "${M316_SCRIPT}"
    --new-checkpoint "${checkpoint}"
    --old-checkpoint "${OLD_CHECKPOINT}"
    --corpus-base "${CORPUS_BASE}"
    --output-dir "${out}"
    --device "${DEVICE}"
    --profile-groups "${groups}"
    --top-k "${TOP_K}"
    --doc-batch-size "${DOC_BATCH_SIZE}"
    --query-batch-size "${QUERY_BATCH_SIZE}"
    --sparse-index-backend "${SPARSE_INDEX_BACKEND}"
    --max-df-ratio "${max_df}")
  for dataset in ${DATASETS}; do
    cmd+=(--dataset "${dataset}")
  done
  printf '%q ' "${cmd[@]}"
  printf '\n'
}

{
  echo "set -euo pipefail"
  printf 'export PYTHONPATH=%q\n' "${PYTHONPATH}"
  echo "echo '[m325_eval_audit] started at '\"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\""
  echo "echo '[m325_eval_audit] output dir: ${OUTPUT_DIR}'"
  echo "echo '[m325_eval_audit] log path: ${LOG_PATH}'"
  echo "mkdir -p '${OUTPUT_DIR}'"
  echo "echo '[m325_eval_audit] running B sweep: A6 0.50'"
  m316_cmd "m316_b_a6_0p50" "${A6_CHECKPOINT}" "B" "0.12"
  echo "echo '[m325_eval_audit] running B sweep: A11 latest'"
  m316_cmd "m316_b_a11_latest" "${A11_LATEST_CHECKPOINT}" "B" "0.12"
  echo "echo '[m325_eval_audit] running B sweep: R4 latest'"
  m316_cmd "m316_b_r4_latest" "${R4_LATEST_CHECKPOINT}" "B" "0.12"
  echo "echo '[m325_eval_audit] running best/latest check: A11 best A,C'"
  m316_cmd "m316_ac_a11_best" "${A11_BEST_CHECKPOINT}" "A,C" "0.12"
  echo "echo '[m325_eval_audit] running best/latest check: R4 best A,C'"
  m316_cmd "m316_ac_r4_best" "${R4_BEST_CHECKPOINT}" "A,C" "0.12"
  echo "echo '[m325_eval_audit] running max_df sensitivity: A11 latest 0.08'"
  m316_cmd "m316_ac_a11_latest_df08" "${A11_LATEST_CHECKPOINT}" "A,C" "0.08"
  echo "echo '[m325_eval_audit] running max_df sensitivity: A11 latest 0.20'"
  m316_cmd "m316_ac_a11_latest_df20" "${A11_LATEST_CHECKPOINT}" "A,C" "0.20"
  echo "echo '[m325_eval_audit] aggregating summary'"
  printf '%q ' "${PYTHON_BIN}" "${SUMMARY_SCRIPT}" --output-dir "${OUTPUT_DIR}"
  printf '\n'
  echo "echo '[m325_eval_audit] finished at '\"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\""
} > "${COMMAND_PATH}"

"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
payload = {
    "session": "${SESSION}",
    "run_id": "${RUN_ID}",
    "repo_root": "${REPO_ROOT}",
    "output_dir": "${OUTPUT_DIR}",
    "log_path": "${LOG_PATH}",
    "command_path": "${COMMAND_PATH}",
    "manifest_path": "${MANIFEST_PATH}",
    "python_bin": "${PYTHON_BIN}",
    "pythonpath": "${PYTHONPATH}",
    "m316_script": "${M316_SCRIPT}",
    "summary_script": "${SUMMARY_SCRIPT}",
    "old_checkpoint": "${OLD_CHECKPOINT}",
    "current_new_checkpoint": "${CURRENT_NEW_CHECKPOINT}",
    "a6_checkpoint": "${A6_CHECKPOINT}",
    "a11_latest_checkpoint": "${A11_LATEST_CHECKPOINT}",
    "a11_best_checkpoint": "${A11_BEST_CHECKPOINT}",
    "r4_latest_checkpoint": "${R4_LATEST_CHECKPOINT}",
    "r4_best_checkpoint": "${R4_BEST_CHECKPOINT}",
    "datasets": "${DATASETS}".split(),
    "device": "${DEVICE}",
    "note": "Detached tmux eval diagnostics only; no training and no checkpoint deletion.",
}
Path("${MANIFEST_PATH}").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n")
PY

tmux new-session -d -s "${SESSION}" -c "${REPO_ROOT}" \
  "bash '${COMMAND_PATH}' 2>&1 | tee '${LOG_PATH}'"
PID="$(tmux list-panes -t "${SESSION}" -F '#{pane_pid}' | head -n 1)"

echo "[m325_eval_audit] started detached session: ${SESSION}"
echo "[m325_eval_audit] pane PID: ${PID}"
echo "[m325_eval_audit] output dir: ${OUTPUT_DIR}"
echo "[m325_eval_audit] log path: ${LOG_PATH}"
echo "[m325_eval_audit] command path: ${COMMAND_PATH}"
echo "[m325_eval_audit] manifest path: ${MANIFEST_PATH}"
echo "[m325_eval_audit] attach: tmux attach -t ${SESSION}"
