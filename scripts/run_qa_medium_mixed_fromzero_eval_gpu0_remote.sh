#!/usr/bin/env bash
set -Eeuo pipefail

# Post-train candidate-root eval for Qa M1 medium mixed from-zero.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
MEDIUM_ROOT="${MEDIUM_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1-v1}"
TRAIN_RUN_ROOT="${TRAIN_RUN_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1-q128d256-b3000-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1-eval-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

SESSION="${SESSION:-ii42_qa_medium_mixed_fromzero_m1_eval_gpu0_v1}"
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
  "${TRAIN_RUN_ROOT}/bm25sae_stagea_best_candidate_mrr20.pt" \
  "${TRAIN_RUN_ROOT}/bm25sae_stagea_step1000.pt" \
  "${TRAIN_RUN_ROOT}/bm25sae_stagea_step2000.pt" \
  "${TRAIN_RUN_ROOT}/bm25sae_stagea_step3000.pt" \
  "${RUNS_ROOT}/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-v1/bm25sae_stagea_best.pt" \
  "${RUNS_ROOT}/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-savepeaks-v1/bm25sae_stagea_step1000.pt" \
  "${QA_DATA_ROOT}/qa_dev_proxy_v2/candidate_rows.jsonl" \
  "${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2/candidate_rows.jsonl" \
  "${MEDIUM_ROOT}/combined/data/qa_dev_medium_source_doc/candidate_rows.jsonl" \
  "${MEDIUM_ROOT}/data/old4/dev/candidate_rows.jsonl"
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
  MEDIUM_ROOT="${MEDIUM_ROOT}" \
  TRAIN_RUN_ROOT="${TRAIN_RUN_ROOT}" \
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

echo "==== QA medium mixed from-zero eval start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "train_run_root=${TRAIN_RUN_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}/evals"
cat >"${OUTPUT_ROOT}/EVAL_DO_NOT_DELETE.md" <<EOF
# QA Medium Mixed From-Zero Eval

This directory contains post-train candidate-root eval outputs for the M1
medium mixed from-zero experiment. Do not delete while the report or promotion
decision references these files.
EOF

CHECKPOINT_SPECS=(
  "m1_best_mrr20|${TRAIN_RUN_ROOT}/bm25sae_stagea_best_candidate_mrr20.pt"
  "m1_step1000|${TRAIN_RUN_ROOT}/bm25sae_stagea_step1000.pt"
  "m1_step2000|${TRAIN_RUN_ROOT}/bm25sae_stagea_step2000.pt"
  "m1_step3000|${TRAIN_RUN_ROOT}/bm25sae_stagea_step3000.pt"
  "qa1_savedbest|${RUNS_ROOT}/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-v1/bm25sae_stagea_best.pt"
  "qa1_savepeak_step1000|${RUNS_ROOT}/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-savepeaks-v1/bm25sae_stagea_step1000.pt"
)
ROOT_SPECS=(
  "qa_dev|${QA_DATA_ROOT}/qa_dev_proxy_v2"
  "qa_heldout|${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2"
  "medium_dev|${MEDIUM_ROOT}/combined/data/qa_dev_medium_source_doc"
  "mix_dev|${MEDIUM_ROOT}/data/old4/dev"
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
        for metric in ('mrr@20', 'mrr@10', 'hit@20', 'hit@10'):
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

echo "==== QA medium mixed from-zero eval done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
RUNS_ROOT='${RUNS_ROOT}' QA_DATA_ROOT='${QA_DATA_ROOT}' MEDIUM_ROOT='${MEDIUM_ROOT}' \
TRAIN_RUN_ROOT='${TRAIN_RUN_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' IMAGE='${IMAGE}' \
SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' EVAL_BATCH_SIZE='${EVAL_BATCH_SIZE}' \
FORCE='${FORCE}' bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
