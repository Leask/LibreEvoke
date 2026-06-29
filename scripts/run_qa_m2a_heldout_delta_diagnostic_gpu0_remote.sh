#!/usr/bin/env bash
set -Eeuo pipefail

# Per-query qa_heldout delta diagnostic for M2/M2a checkpoints.
# Eval-only. Uses remote GPU0 and writes TSV/JSON diagnostics; does not train.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
M1B_TRAIN_RUN="${M1B_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1}"
M2_TRAIN_RUN="${M2_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-q128d256-medium-b2000-v1}"
M2A_TRAIN_RUN="${M2A_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m2a-noharm-repair-q128d256-b1000-v1}"
CANDIDATE_ROOT="${CANDIDATE_ROOT:-${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m2a-heldout-delta-diagnostic-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

SESSION="${SESSION:-ii42_qa_m2a_heldout_delta_diag_gpu0_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/candidate_delta_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/candidate_delta_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_candidate_delta_report.py" \
  "${CANDIDATE_ROOT}/candidate_rows.jsonl" \
  "${CANDIDATE_ROOT}/documents.jsonl" \
  "${CANDIDATE_ROOT}/queries.jsonl" \
  "${M1B_TRAIN_RUN}/bm25sae_stagea_step3000.pt" \
  "${M2_TRAIN_RUN}/bm25sae_stagea_step1000.pt" \
  "${M2A_TRAIN_RUN}/bm25sae_stagea_step250.pt" \
  "${M2A_TRAIN_RUN}/bm25sae_stagea_step500.pt" \
  "${M2A_TRAIN_RUN}/bm25sae_stagea_step750.pt" \
  "${M2A_TRAIN_RUN}/bm25sae_stagea_step1000.pt"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  DIFFSAE_DIR="${DIFFSAE_DIR}" \
  M1B_TRAIN_RUN="${M1B_TRAIN_RUN}" \
  M2_TRAIN_RUN="${M2_TRAIN_RUN}" \
  M2A_TRAIN_RUN="${M2A_TRAIN_RUN}" \
  CANDIDATE_ROOT="${CANDIDATE_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  IMAGE="${IMAGE}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M2a heldout delta diagnostic start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "candidate_root=${CANDIDATE_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}"
cat >"${OUTPUT_ROOT}/DIAGNOSTIC_DO_NOT_DELETE.md" <<EOF
# QA M2a Heldout Delta Diagnostic

This directory contains per-query and per-family delta diagnostics for QA
heldout candidate-root evals. Do not delete while the M2/M2a report references
these files.
EOF

docker rm -f "${SESSION}_docker" >/dev/null 2>&1 || true
docker run --rm \
  --name "${SESSION}_docker" \
  --gpus "device=0" \
  --shm-size 8g \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_DIR}/src" \
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
  -v "${REPO_ROOT}:${REPO_ROOT}" \
  -v "${DIFFSAE_DIR}:${DIFFSAE_DIR}" \
  -w "${REPO_ROOT}" \
  "${IMAGE}" \
  python3 scripts/research_sae_qa_candidate_delta_report.py \
    --candidate-root "${CANDIDATE_ROOT}" \
    --baseline "m1b_step3000=${M1B_TRAIN_RUN}/bm25sae_stagea_step3000.pt" \
    --candidate "m2_step1000=${M2_TRAIN_RUN}/bm25sae_stagea_step1000.pt" \
    --candidate "m2a_step250=${M2A_TRAIN_RUN}/bm25sae_stagea_step250.pt" \
    --candidate "m2a_step500=${M2A_TRAIN_RUN}/bm25sae_stagea_step500.pt" \
    --candidate "m2a_step750=${M2A_TRAIN_RUN}/bm25sae_stagea_step750.pt" \
    --candidate "m2a_step1000=${M2A_TRAIN_RUN}/bm25sae_stagea_step1000.pt" \
    --output-dir "${OUTPUT_ROOT}" \
    --candidate-k 160 \
    --eval-batch-size "${EVAL_BATCH_SIZE}" \
    --device cuda \
    --matmul-precision high \
    --indexed-doc-bank \
    --top-k-examples 200

echo "==== QA M2a heldout delta diagnostic done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
M1B_TRAIN_RUN='${M1B_TRAIN_RUN}' M2_TRAIN_RUN='${M2_TRAIN_RUN}' M2A_TRAIN_RUN='${M2A_TRAIN_RUN}' \
CANDIDATE_ROOT='${CANDIDATE_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' IMAGE='${IMAGE}' SESSION='${SESSION}' \
LOG_PATH='${LOG_PATH}' EVAL_BATCH_SIZE='${EVAL_BATCH_SIZE}' FORCE='${FORCE}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
