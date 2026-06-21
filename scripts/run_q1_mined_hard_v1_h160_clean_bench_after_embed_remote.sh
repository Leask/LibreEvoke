#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_mined_hard_v1_h160_clean_bench_after_embed.log}"
EMBED_SESSION="${EMBED_SESSION:-q1_mined_hard_v1_h160_embed_gpu0}"
BENCH_BATCHES="${BENCH_BATCHES:-4 8 12 16}"
POLL_SECONDS="${POLL_SECONDS:-60}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== H160 clean bench-after-embed watcher start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "embed_session=${EMBED_SESSION}"
echo "script_root=${SCRIPT_ROOT}"
echo "bench_batches=${BENCH_BATCHES}"
echo "log_path=${LOG_PATH}"

while tmux has-session -t "${EMBED_SESSION}" 2>/dev/null; do
  echo "embedding session still running $(date -Is)"
  sleep "${POLL_SECONDS}"
done

echo "embedding session absent $(date -Is)"
echo "---- audit H160 embedded roots start $(date -Is) ----"
python3 "${SCRIPT_ROOT}/audit_q1_h160_embedded_roots.py" \
  --root "${REMOTE_ROOT}/runs/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean" \
  | tee "${LOG_DIR}/q1_mined_hard_v1_h160_embedded_audit.json"
echo "---- audit H160 embedded roots done $(date -Is) ----"

echo "---- H160 clean batch bench start $(date -Is) ----"
cd "${SCRIPT_ROOT}"
RUN_BENCH=1 \
RUN_TRAIN=0 \
BENCH_BATCHES="${BENCH_BATCHES}" \
./run_q1_mined_hard_v1_h160_clean_gpu0.sh
echo "---- H160 clean batch bench done $(date -Is) ----"

echo "==== H160 clean bench-after-embed watcher done $(date -Is) ===="
