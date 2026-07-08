#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"

S30B_RUN_NAME="${S30B_RUN_NAME:-ii42-rankstage-l2-s30b-sae-synthetic-hotpotqa-train-subset-q20000-bg150000_20260707T213930Z}"
S30B_SESSION="${S30B_SESSION:-rankstage_l2_s27c_sae_synthetic_${S30B_RUN_NAME}}"
HOTPOTQA_ROOT="${HOTPOTQA_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/${S30B_RUN_NAME}/candidate_roots/hotpotqa_m6e_sae_top20_qwen_pseudo}"
POLL_INTERVAL_SECONDS="${POLL_INTERVAL_SECONDS:-300}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-144}"

TRAIN_RUN_NAME="${TRAIN_RUN_NAME:-ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_$(date -u +%Y%m%dT%H%M%SZ)}"
TRAIN_SESSION="${TRAIN_SESSION:-rankstage_l2_s31a_mixed7_hotpotqa_atom_transformer_${TRAIN_RUN_NAME}}"
TRAIN_OUTPUT_ROOT="${TRAIN_OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/${TRAIN_RUN_NAME}}"

OOD_RUN_NAME="${OOD_RUN_NAME:-ii42-rankstage-l2-s31b-mixed7-hotpotqa-best-ood-q1_$(date -u +%Y%m%dT%H%M%SZ)}"
OOD_SESSION="${OOD_SESSION:-rankstage_l2_s24b_transformer_ood_eval_${OOD_RUN_NAME}}"
OOD_OUTPUT_ROOT="${OOD_OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s24-transformer-ood-eval-v1/${OOD_RUN_NAME}}"

SESSION_NAME="${SESSION_NAME:-rankstage_l2_s31b_wait_hotpotqa_train_eval_${TRAIN_RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== RankStage-L2 S31b wait HotpotQA -> train -> OOD eval start \$(date -Is) ===="
echo "hotpotqa_root=${HOTPOTQA_ROOT}"
echo "s30b_session=${S30B_SESSION}"
echo "train_run_name=${TRAIN_RUN_NAME}"
echo "train_session=${TRAIN_SESSION}"
echo "train_output_root=${TRAIN_OUTPUT_ROOT}"
echo "ood_run_name=${OOD_RUN_NAME}"
echo "ood_session=${OOD_SESSION}"
echo "ood_output_root=${OOD_OUTPUT_ROOT}"
echo "poll_interval_seconds=${POLL_INTERVAL_SECONDS}"
echo "gpu_policy=child jobs use GPU0 only"

for attempt in \$(seq 1 "${MAX_ATTEMPTS}"); do
  if [[ -s "${HOTPOTQA_ROOT}/candidate_rows.jsonl" ]]; then
    echo "[wait_hotpotqa] pseudo root ready \$(date -Is)"
    break
  fi
  if ! tmux has-session -t "${S30B_SESSION}" >/dev/null 2>&1; then
    echo "[wait_hotpotqa] S30B session ended but pseudo root is missing: ${HOTPOTQA_ROOT}" >&2
    exit 2
  fi
  echo "[wait_hotpotqa] attempt=\${attempt} \$(date -Is)"
  sleep "${POLL_INTERVAL_SECONDS}"
done

if [[ ! -s "${HOTPOTQA_ROOT}/candidate_rows.jsonl" ]]; then
  echo "[wait_hotpotqa] timeout waiting for pseudo root" >&2
  exit 3
fi

cd "${REPO_ROOT}"
echo "[launch_train] \$(date -Is)"
HOTPOTQA_ROOT="${HOTPOTQA_ROOT}" \\
RUN_NAME="${TRAIN_RUN_NAME}" \\
OUTPUT_ROOT="${TRAIN_OUTPUT_ROOT}" \\
TRAIN_STEPS="${TRAIN_STEPS:-3000}" \\
bash scripts/run_rankstage_l2_s31a_mixed7_hotpotqa_atom_transformer_gpu0.sh

for attempt in \$(seq 1 "${MAX_ATTEMPTS}"); do
  if [[ -s "${TRAIN_OUTPUT_ROOT}/rankstage_l2_atom_transformer_best.pt" && -s "${TRAIN_OUTPUT_ROOT}/rankstage_l2_atom_transformer_summary.json" ]]; then
    echo "[wait_train] training done \$(date -Is)"
    break
  fi
  if ! tmux has-session -t "${TRAIN_SESSION}" >/dev/null 2>&1; then
    echo "[wait_train] train session ended before best checkpoint/summary appeared: ${TRAIN_OUTPUT_ROOT}" >&2
    exit 4
  fi
  echo "[wait_train] attempt=\${attempt} \$(date -Is)"
  sleep "${POLL_INTERVAL_SECONDS}"
done

if [[ ! -s "${TRAIN_OUTPUT_ROOT}/rankstage_l2_atom_transformer_best.pt" ]]; then
  echo "[wait_train] timeout waiting for best checkpoint" >&2
  exit 5
fi

echo "[launch_ood_eval] \$(date -Is)"
HEAD_CHECKPOINT="${TRAIN_OUTPUT_ROOT}/rankstage_l2_atom_transformer_best.pt" \\
RUN_NAME="${OOD_RUN_NAME}" \\
OUTPUT_ROOT="${OOD_OUTPUT_ROOT}" \\
bash scripts/run_rankstage_l2_s24b_transformer_ood_eval_gpu0.sh

echo "==== RankStage-L2 S31b launched OOD eval \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "hotpotqa_root=${HOTPOTQA_ROOT}"
echo "train_output_root=${TRAIN_OUTPUT_ROOT}"
echo "ood_output_root=${OOD_OUTPUT_ROOT}"
