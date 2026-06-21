#!/usr/bin/env bash
set -euo pipefail

SESSION="${SESSION:-ii42_rlt_sae_q1_m441_train_surface_proxy_v1}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
WORK_ROOT="${WORK_ROOT:-/home/huoju}"
RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
ROOT_BASE="${ROOT_BASE:-${RUNS_ROOT}/ii42-rlt-sae-q1-m441-train-m310-roots-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m441-train-surface-proxy-v1}"
LOG_DIR="${LOG_DIR:-/home/huoju/leask/logs}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
RUN_NAMES="${RUN_NAMES:-m428a m437a m438a m440f}"
LATENT_WEIGHT="${LATENT_WEIGHT:-0.35}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-96}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-64}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-64}"
FORCE="${FORCE:-0}"

M428A_CHECKPOINT="${M428A_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1/bm25sae_stageb_best.pt}"
M437A_CHECKPOINT="${M437A_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1/bm25sae_stageb_best.pt}"
M438A_CHECKPOINT="${M438A_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt}"
M440F_CHECKPOINT="${M440F_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1/bm25sae_stageb_best.pt}"

mkdir -p "${OUTPUT_ROOT}/logs" "${LOG_DIR}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_PATH="${LOG_DIR}/${SESSION}.log"
COMMAND_PATH="${OUTPUT_ROOT}/logs/${SESSION}_${RUN_ID}.command.sh"
MANIFEST_PATH="${OUTPUT_ROOT}/logs/${SESSION}_${RUN_ID}.manifest.json"

fail() {
  echo "[m441_train_surface_proxy] ERROR: $*" >&2
  exit 1
}

checkpoint_for_run() {
  case "$1" in
    m428a) printf '%s\n' "${M428A_CHECKPOINT}" ;;
    m437a) printf '%s\n' "${M437A_CHECKPOINT}" ;;
    m438a) printf '%s\n' "${M438A_CHECKPOINT}" ;;
    m440f) printf '%s\n' "${M440F_CHECKPOINT}" ;;
    *) fail "unknown run name: $1" ;;
  esac
}

command -v tmux >/dev/null 2>&1 || fail "tmux not found"
[[ -f "${REPO_ROOT}/scripts/run_ii42_m310b_cached_gate_dataset.sh" ]] || fail "missing cached gate runner"
[[ -d "${DIFFSAE_ROOT}" ]] || fail "missing diffsae root: ${DIFFSAE_ROOT}"

for dataset in ${DATASETS}; do
  [[ -f "${ROOT_BASE}/${dataset}/documents.jsonl" ]] || fail "missing documents for ${dataset}"
  [[ -f "${ROOT_BASE}/${dataset}/queries.jsonl" ]] || fail "missing query embeddings for ${dataset}"
  [[ -f "${ROOT_BASE}/${dataset}/quality_qrels.json" ]] || fail "missing qrels for ${dataset}"
done

for run_name in ${RUN_NAMES}; do
  checkpoint="$(checkpoint_for_run "${run_name}")"
  [[ -f "${checkpoint}" ]] || fail "missing checkpoint for ${run_name}: ${checkpoint}"
done

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  if [[ "${FORCE}" != "1" ]]; then
    fail "tmux session exists: ${SESSION}; set FORCE=1 to replace"
  fi
  tmux kill-session -t "${SESSION}"
fi

{
  echo "set -euo pipefail"
  echo "echo '[m441_train_surface_proxy] started at '\"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\""
  printf 'echo %q\n' "[m441_train_surface_proxy] output root: ${OUTPUT_ROOT}"
  printf 'echo %q\n' "[m441_train_surface_proxy] log path: ${LOG_PATH}"
  for run_name in ${RUN_NAMES}; do
    checkpoint="$(checkpoint_for_run "${run_name}")"
    for dataset in ${DATASETS}; do
      dataset_root="${ROOT_BASE}/${dataset}"
      output_base="${OUTPUT_ROOT}/${run_name}/${dataset}_q64d96_train_surface"
      cache_prefix="m441_${run_name}_${dataset}_q64d96_train"
      printf 'echo %q\n' "[m441_train_surface_proxy] run=${run_name} dataset=${dataset}"
      printf 'CHECKPOINT=%q ENCODE_DOC_FEATURE_K=%q ENCODE_QUERY_FEATURE_K=%q DOC_ACTIVE_K=%q QUERY_ACTIVE_K=%q LATENT_WEIGHT=%q CACHE_PREFIX=%q WORK_ROOT=%q REPO_ROOT=%q DIFFSAE_ROOT=%q %q %q %q %q\n' \
        "${checkpoint}" \
        "${ENCODE_DOC_FEATURE_K}" \
        "${ENCODE_QUERY_FEATURE_K}" \
        "${DOC_ACTIVE_K}" \
        "${QUERY_ACTIVE_K}" \
        "${LATENT_WEIGHT}" \
        "${cache_prefix}" \
        "${WORK_ROOT}" \
        "${REPO_ROOT}" \
        "${DIFFSAE_ROOT}" \
        "${REPO_ROOT}/scripts/run_ii42_m310b_cached_gate_dataset.sh" \
        "${dataset}" \
        "${dataset_root}" \
        "${output_base}"
    done
  done
  echo "echo '[m441_train_surface_proxy] finished at '\"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\""
} > "${COMMAND_PATH}"
chmod +x "${COMMAND_PATH}"

python3 - <<PY
import json
from pathlib import Path

payload = {
    "session": "${SESSION}",
    "run_id": "${RUN_ID}",
    "repo_root": "${REPO_ROOT}",
    "work_root": "${WORK_ROOT}",
    "runs_root": "${RUNS_ROOT}",
    "root_base": "${ROOT_BASE}",
    "output_root": "${OUTPUT_ROOT}",
    "log_path": "${LOG_PATH}",
    "command_path": "${COMMAND_PATH}",
    "manifest_path": "${MANIFEST_PATH}",
    "datasets": "${DATASETS}".split(),
    "run_names": "${RUN_NAMES}".split(),
    "latent_weight": "${LATENT_WEIGHT}",
    "encode_doc_feature_k": "${ENCODE_DOC_FEATURE_K}",
    "encode_query_feature_k": "${ENCODE_QUERY_FEATURE_K}",
    "doc_active_k": "${DOC_ACTIVE_K}",
    "query_active_k": "${QUERY_ACTIVE_K}",
    "checkpoints": {
        "m428a": "${M428A_CHECKPOINT}",
        "m437a": "${M437A_CHECKPOINT}",
        "m438a": "${M438A_CHECKPOINT}",
        "m440f": "${M440F_CHECKPOINT}",
    },
    "note": "Detached train-split M310-style surface proxy eval only; no training and no checkpoint deletion.",
}
Path("${MANIFEST_PATH}").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
PY

tmux new-session -d -s "${SESSION}" -c "${REPO_ROOT}" \
  "bash '${COMMAND_PATH}' 2>&1 | tee '${LOG_PATH}'"
PID="$(tmux list-panes -t "${SESSION}" -F '#{pane_pid}' | head -n 1)"

echo "[m441_train_surface_proxy] started detached session: ${SESSION}"
echo "[m441_train_surface_proxy] pane PID: ${PID}"
echo "[m441_train_surface_proxy] output root: ${OUTPUT_ROOT}"
echo "[m441_train_surface_proxy] log path: ${LOG_PATH}"
echo "[m441_train_surface_proxy] command path: ${COMMAND_PATH}"
echo "[m441_train_surface_proxy] manifest path: ${MANIFEST_PATH}"
echo "[m441_train_surface_proxy] attach: tmux attach -t ${SESSION}"
