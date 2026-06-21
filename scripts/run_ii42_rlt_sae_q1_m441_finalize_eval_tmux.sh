#!/usr/bin/env bash
set -euo pipefail

SESSION="${SESSION:-ii42_rlt_sae_q1_m441_m440f_fiqa_eval_finalize_v2}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
WORK_ROOT="${WORK_ROOT:-/home/huoju}"
DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
SURFACE_ROOT="${SURFACE_ROOT:-/home/huoju/leask/runs/ii42-rlt-sae-q1-m441-train-surface-proxy-v1/m440f/fiqa_q64d96_train_surface/cache_miss}"
OUTPUT_JSON="${OUTPUT_JSON:-${SURFACE_ROOT}/m310_eval.json}"
LOG_PATH="${LOG_PATH:-/home/huoju/leask/logs/${SESSION}.log}"
RUN_IN_TMUX="${RUN_IN_TMUX:-0}"
FORCE="${FORCE:-0}"

fail() {
  echo "[m441_finalize_eval] ERROR: $*" >&2
  exit 1
}

[[ -d "${REPO_ROOT}" ]] || fail "missing repo root: ${REPO_ROOT}"
[[ -f "${SURFACE_ROOT}/posting_surface.jsonl" ]] || fail "missing posting surface: ${SURFACE_ROOT}/posting_surface.jsonl"
mkdir -p "$(dirname "${LOG_PATH}")" "$(dirname "${OUTPUT_JSON}")"

if [[ "${RUN_IN_TMUX}" = "1" ]]; then
  echo "[m441_finalize_eval] started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "[m441_finalize_eval] surface_root=${SURFACE_ROOT}"
  echo "[m441_finalize_eval] output_json=${OUTPUT_JSON}"
  docker run --rm --ipc=host \
    -e SURFACE_ROOT="${SURFACE_ROOT}" \
    -e OUTPUT_JSON="${OUTPUT_JSON}" \
    -v "${WORK_ROOT}:${WORK_ROOT}" \
    -w "${REPO_ROOT}" \
    "${DOCKER_IMAGE}" \
    bash -lc 'export PYTHONPATH=scripts; python3 scripts/research_sae_m310_latent_bm25_canary.py --surface-root "${SURFACE_ROOT}" --output-json "${OUTPUT_JSON}" --strict'
  echo "[m441_finalize_eval] finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 0
fi

command -v tmux >/dev/null 2>&1 || fail "tmux not found"
if tmux has-session -t "${SESSION}" 2>/dev/null; then
  if [[ "${FORCE}" != "1" ]]; then
    fail "tmux session exists: ${SESSION}; set FORCE=1 to replace"
  fi
  tmux kill-session -t "${SESSION}"
fi

tmux new-session -d -s "${SESSION}" -c "${REPO_ROOT}" \
  "RUN_IN_TMUX=1 SURFACE_ROOT='${SURFACE_ROOT}' OUTPUT_JSON='${OUTPUT_JSON}' REPO_ROOT='${REPO_ROOT}' WORK_ROOT='${WORK_ROOT}' DOCKER_IMAGE='${DOCKER_IMAGE}' bash '${REPO_ROOT}/scripts/run_ii42_rlt_sae_q1_m441_finalize_eval_tmux.sh' 2>&1 | tee '${LOG_PATH}'"
PID="$(tmux list-panes -t "${SESSION}" -F '#{pane_pid}' | head -n 1)"

echo "[m441_finalize_eval] started detached session: ${SESSION}"
echo "[m441_finalize_eval] pane PID: ${PID}"
echo "[m441_finalize_eval] surface root: ${SURFACE_ROOT}"
echo "[m441_finalize_eval] output json: ${OUTPUT_JSON}"
echo "[m441_finalize_eval] log path: ${LOG_PATH}"
