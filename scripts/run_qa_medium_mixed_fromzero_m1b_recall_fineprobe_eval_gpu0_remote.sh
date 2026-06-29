#!/usr/bin/env bash
set -Eeuo pipefail

# Post-train recall eval for the Qa M1b 3000-3400 fine-probe checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
M1_DATA_ROOT="${M1_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1-v1}"
M1B_DATA_ROOT="${M1B_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1}"
BASE_TRAIN_RUN_ROOT="${BASE_TRAIN_RUN_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1}"
FINE_TRAIN_RUN_ROOT="${FINE_TRAIN_RUN_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-recall-fineprobe-3000-3400-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-recall-fineprobe-3000-3400-eval-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

SESSION="${SESSION:-ii42_qa_medium_mixed_fromzero_m1b_recall_fineprobe_eval_gpu0_v1}"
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
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/eval_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/eval_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_q2_eval_checkpoint_groups.py" \
  "${BASE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3000.pt" \
  "${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3050.pt" \
  "${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3100.pt" \
  "${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3150.pt" \
  "${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3200.pt" \
  "${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3250.pt" \
  "${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3300.pt" \
  "${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3350.pt" \
  "${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3400.pt" \
  "${RUNS_ROOT}/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-v1/bm25sae_stagea_best.pt" \
  "${QA_DATA_ROOT}/qa_dev_proxy_v2/candidate_rows.jsonl" \
  "${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2/candidate_rows.jsonl" \
  "${M1_DATA_ROOT}/combined/data/qa_dev_medium_source_doc/candidate_rows.jsonl" \
  "${M1B_DATA_ROOT}/data/full_old_plus_new/dev/candidate_rows.jsonl"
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
  RUNS_ROOT="${RUNS_ROOT}" \
  QA_DATA_ROOT="${QA_DATA_ROOT}" \
  M1_DATA_ROOT="${M1_DATA_ROOT}" \
  M1B_DATA_ROOT="${M1B_DATA_ROOT}" \
  BASE_TRAIN_RUN_ROOT="${BASE_TRAIN_RUN_ROOT}" \
  FINE_TRAIN_RUN_ROOT="${FINE_TRAIN_RUN_ROOT}" \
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

echo "==== QA M1b recall fine-probe eval start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "base_train_run_root=${BASE_TRAIN_RUN_ROOT}"
echo "fine_train_run_root=${FINE_TRAIN_RUN_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}/evals"
cat >"${OUTPUT_ROOT}/EVAL_DO_NOT_DELETE.md" <<EOF
# QA M1b Recall Fine-Probe Eval

This directory contains recall/admission eval outputs for the M1b 3000-3400
fine-probe checkpoints. Do not delete while the report or promotion decision
references these files.
EOF

CHECKPOINT_SPECS=(
  "qa1_savedbest|${RUNS_ROOT}/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-v1/bm25sae_stagea_best.pt"
  "m1b_step3000|${BASE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3000.pt"
  "m1b_fine_step3050|${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3050.pt"
  "m1b_fine_step3100|${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3100.pt"
  "m1b_fine_step3150|${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3150.pt"
  "m1b_fine_step3200|${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3200.pt"
  "m1b_fine_step3250|${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3250.pt"
  "m1b_fine_step3300|${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3300.pt"
  "m1b_fine_step3350|${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3350.pt"
  "m1b_fine_step3400|${FINE_TRAIN_RUN_ROOT}/bm25sae_stagea_step3400.pt"
)
ROOT_SPECS=(
  "qa_dev|${QA_DATA_ROOT}/qa_dev_proxy_v2"
  "qa_heldout|${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2"
  "medium_dev|${M1_DATA_ROOT}/combined/data/qa_dev_medium_source_doc"
  "mix_dev_fullold|${M1B_DATA_ROOT}/data/full_old_plus_new/dev"
)

run_eval() {
  local ckpt_label="$1"
  local checkpoint="$2"
  local root_label="$3"
  local candidate_root="$4"
  local output="${OUTPUT_ROOT}/evals/${ckpt_label}__${root_label}.json"
  if [[ -s "${output}" && "${FORCE}" != "1" ]]; then
    echo "skip existing ${output}"
    return
  fi
  local container="${SESSION}_${ckpt_label}_${root_label}"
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
    python3 scripts/research_sae_q2_eval_checkpoint_groups.py \
      --candidate-root "${candidate_root}" \
      --checkpoint "${checkpoint}" \
      --output "${output}" \
      --candidate-k 160 \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      --device cuda \
      --matmul-precision high \
      --indexed-doc-bank \
      --profile-name "${ckpt_label}:${root_label}" \
      --include-substring "family:"
}

for ckpt_spec in "${CHECKPOINT_SPECS[@]}"; do
  IFS='|' read -r ckpt_label checkpoint <<<"${ckpt_spec}"
  for root_spec in "${ROOT_SPECS[@]}"; do
    IFS='|' read -r root_label candidate_root <<<"${root_spec}"
    echo "eval ${ckpt_label} on ${root_label}"
    run_eval "${ckpt_label}" "${checkpoint}" "${root_label}" "${candidate_root}"
  done
done

python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ['OUTPUT_ROOT'])
rows = []
for path in sorted((root / 'evals').glob('*.json')):
    label = path.stem
    ckpt, surface = label.split('__', 1)
    payload = json.load(open(path, encoding='utf-8'))
    all_group = payload['groups']['all']
    row = {
        'checkpoint_label': ckpt,
        'surface': surface,
        'path': str(path),
        'rows': all_group['rows'],
    }
    for scorer in ('sae_model', 'bm25_sae_model', 'bm25'):
        metrics = all_group.get(scorer) or {}
        for metric in ('mrr@20', 'mrr@10', 'hit@100', 'hit@50', 'hit@20', 'hit@10', 'hit@5', 'hit@1'):
            row[f'{scorer}.{metric}'] = metrics.get(metric)
    rows.append(row)

by_surface = {}
for row in rows:
    by_surface.setdefault(row['surface'], {})[row['checkpoint_label']] = row

summary = {
    'output_root': str(root),
    'rows': rows,
    'by_surface': by_surface,
}
(root / 'eval_summary.json').write_text(
    json.dumps(summary, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({'summary': str(root / 'eval_summary.json'), 'evals': len(rows)}, sort_keys=True))
PY

echo "==== QA M1b recall fine-probe eval done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
RUNS_ROOT='${RUNS_ROOT}' QA_DATA_ROOT='${QA_DATA_ROOT}' M1_DATA_ROOT='${M1_DATA_ROOT}' \
M1B_DATA_ROOT='${M1B_DATA_ROOT}' BASE_TRAIN_RUN_ROOT='${BASE_TRAIN_RUN_ROOT}' \
FINE_TRAIN_RUN_ROOT='${FINE_TRAIN_RUN_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' \
IMAGE='${IMAGE}' SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' EVAL_BATCH_SIZE='${EVAL_BATCH_SIZE}' \
FORCE='${FORCE}' bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
