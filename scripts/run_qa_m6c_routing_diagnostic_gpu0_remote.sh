#!/usr/bin/env bash
set -Eeuo pipefail

# M6c per-query/per-family routing diagnostic.
# This does not train. It compares candidate checkpoints against M5b step9000
# on the two recall gate surfaces and writes per-query/family hit deltas.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
M1B_DATA_ROOT="${M1B_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m6c-routing-diagnostic-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

BASELINE_LABEL="${BASELINE_LABEL:-m5b_step9000}"
BASELINE_CHECKPOINT="${BASELINE_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1/bm25sae_stagea_step9000.pt}"
CANDIDATE_SPECS="${CANDIDATE_SPECS:-m5d_step8000=${RUNS_ROOT}/ii42-qa-m5d-dynamic-hardneg-fromzero-q128d256-b10000-v1/bm25sae_stagea_step8000.pt,m5f_step9500=${RUNS_ROOT}/ii42-qa-m5f-familybalanced-hardneg-fromzero-q128d256-b10000-v1/bm25sae_stagea_step9500.pt,m5h_step8500=${RUNS_ROOT}/ii42-qa-m5h-rankloss-off-fromzero-q128d256-b10000-v1/bm25sae_stagea_step8500.pt}"

SESSION="${SESSION:-ii42_qa_m6c_routing_diagnostic_gpu0_v1}"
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
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/routing_diagnostic_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/routing_diagnostic_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_candidate_delta_report.py" \
  "${BASELINE_CHECKPOINT}" \
  "${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2/candidate_rows.jsonl" \
  "${M1B_DATA_ROOT}/data/full_old_plus_new/dev/candidate_rows.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

IFS=',' read -r -a candidate_specs <<<"${CANDIDATE_SPECS}"
for spec in "${candidate_specs[@]}"; do
  candidate_path="${spec#*=}"
  if ! ssh "${REMOTE_HOST}" "test -s '${candidate_path}'"; then
    echo "missing candidate checkpoint: ${candidate_path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  DIFFSAE_DIR="${DIFFSAE_DIR}" \
  RUNS_ROOT="${RUNS_ROOT}" \
  QA_DATA_ROOT="${QA_DATA_ROOT}" \
  M1B_DATA_ROOT="${M1B_DATA_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  IMAGE="${IMAGE}" \
  BASELINE_LABEL="${BASELINE_LABEL}" \
  BASELINE_CHECKPOINT="${BASELINE_CHECKPOINT}" \
  CANDIDATE_SPECS="${CANDIDATE_SPECS}" \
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

echo "==== QA M6c routing diagnostic start $(date -Is) ===="
echo "baseline=${BASELINE_LABEL}=${BASELINE_CHECKPOINT}"
echo "candidates=${CANDIDATE_SPECS}"
echo "output_root=${OUTPUT_ROOT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}"
cat >"${OUTPUT_ROOT}/DIAGNOSTIC_DO_NOT_DELETE.md" <<EOF
# QA M6c Routing Diagnostic

This directory contains per-query and per-family checkpoint delta diagnostics.
Do not delete while M6 routing conclusions reference these files.
EOF

if [[ "${FORCE}" == "1" ]]; then
  rm -f "${OUTPUT_ROOT}/routing_diagnostic_summary.json"
fi

ROOT_SPECS=(
  "qa_heldout|${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2"
  "mix_dev_fullold|${M1B_DATA_ROOT}/data/full_old_plus_new/dev"
)

SUMMARY_FILES=()
for root_spec in "${ROOT_SPECS[@]}"; do
  IFS='|' read -r root_label candidate_root <<<"${root_spec}"
  out_dir="${OUTPUT_ROOT}/${root_label}"
  mkdir -p "${out_dir}"
  candidate_args=()
  IFS=',' read -r -a specs <<<"${CANDIDATE_SPECS}"
  for spec in "${specs[@]}"; do
    candidate_args+=(--candidate "${spec}")
  done
  container="${SESSION}_${root_label}"
  container="${container//[^A-Za-z0-9_]/_}"
  docker rm -f "${container}" >/dev/null 2>&1 || true
  docker run --rm \
    --name "${container}" \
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
      --candidate-root "${candidate_root}" \
      --baseline "${BASELINE_LABEL}=${BASELINE_CHECKPOINT}" \
      "${candidate_args[@]}" \
      --output-dir "${out_dir}" \
      --candidate-k 160 \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      --device cuda \
      --matmul-precision high \
      --indexed-doc-bank \
      --top-k-examples 120
  SUMMARY_FILES+=("${out_dir}/candidate_delta_summary.json")
done

python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ['OUTPUT_ROOT'])
summary = {
    'baseline': os.environ['BASELINE_LABEL'],
    'baseline_checkpoint': os.environ['BASELINE_CHECKPOINT'],
    'candidate_specs': os.environ['CANDIDATE_SPECS'].split(','),
    'surfaces': {},
}
for path in sorted(root.glob('*/candidate_delta_summary.json')):
    surface = path.parent.name
    payload = json.load(open(path, encoding='utf-8'))
    summary['surfaces'][surface] = payload
(root / 'routing_diagnostic_summary.json').write_text(
    json.dumps(summary, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({'summary': str(root / 'routing_diagnostic_summary.json')}, sort_keys=True))
PY

echo "==== QA M6c routing diagnostic done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
RUNS_ROOT='${RUNS_ROOT}' QA_DATA_ROOT='${QA_DATA_ROOT}' M1B_DATA_ROOT='${M1B_DATA_ROOT}' \
OUTPUT_ROOT='${OUTPUT_ROOT}' IMAGE='${IMAGE}' BASELINE_LABEL='${BASELINE_LABEL}' \
BASELINE_CHECKPOINT='${BASELINE_CHECKPOINT}' CANDIDATE_SPECS='${CANDIDATE_SPECS}' \
SESSION='${SESSION}' EVAL_BATCH_SIZE='${EVAL_BATCH_SIZE}' FORCE='${FORCE}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started tmux=${SESSION}"
echo "log=${LOG_PATH}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
