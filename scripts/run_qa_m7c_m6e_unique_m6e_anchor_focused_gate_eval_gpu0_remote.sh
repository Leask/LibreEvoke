#!/usr/bin/env bash
set -Eeuo pipefail

# Focused gate eval for M7c against the current M6e recall anchor.
# Eval-only, GPU0. This avoids the legacy M1B-centered gate wrapper.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
M1B_DATA_ROOT="${M1B_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1}"
M6E_TRAIN_RUN="${M6E_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1}"
M7C_TRAIN_RUN="${M7C_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m7c-m6e-unique-q192d384-fromzero-b10000-v1}"
CANDIDATE_LABEL_PREFIX="${CANDIDATE_LABEL_PREFIX:-m7c}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7c-m6e-unique-m6e-anchor-focused-gate-eval-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
SESSION="${SESSION:-ii42_qa_m7c_m6e_unique_m6e_anchor_focused_gate_eval_gpu0_v1}"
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
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/m6e_anchor_focused_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/m6e_anchor_focused_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_q2_eval_checkpoint_groups.py" \
  "${M6E_TRAIN_RUN}/bm25sae_stagea_step4000.pt" \
  "${M7C_TRAIN_RUN}/bm25sae_stagea_step3000.pt" \
  "${M7C_TRAIN_RUN}/bm25sae_stagea_step4000.pt" \
  "${M7C_TRAIN_RUN}/bm25sae_stagea_step5000.pt" \
  "${M7C_TRAIN_RUN}/bm25sae_stagea_step5500.pt" \
  "${M7C_TRAIN_RUN}/bm25sae_stagea_step7000.pt" \
  "${M7C_TRAIN_RUN}/bm25sae_stagea_step7500.pt" \
  "${M7C_TRAIN_RUN}/bm25sae_stagea_step8500.pt" \
  "${M7C_TRAIN_RUN}/bm25sae_stagea_step9000.pt" \
  "${M7C_TRAIN_RUN}/bm25sae_stagea_step10000.pt" \
  "${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2/candidate_rows.jsonl" \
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
  QA_DATA_ROOT="${QA_DATA_ROOT}" \
  M1B_DATA_ROOT="${M1B_DATA_ROOT}" \
  M6E_TRAIN_RUN="${M6E_TRAIN_RUN}" \
  M7C_TRAIN_RUN="${M7C_TRAIN_RUN}" \
  CANDIDATE_LABEL_PREFIX="${CANDIDATE_LABEL_PREFIX}" \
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

echo "==== QA ${CANDIDATE_LABEL_PREFIX} M6e-anchor focused gate eval start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "m6e_train_run=${M6E_TRAIN_RUN}"
echo "m7c_train_run=${M7C_TRAIN_RUN}"
echo "candidate_label_prefix=${CANDIDATE_LABEL_PREFIX}"
echo "output_root=${OUTPUT_ROOT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}/evals"
cat >"${OUTPUT_ROOT}/EVAL_DO_NOT_DELETE.md" <<EOF
# QA ${CANDIDATE_LABEL_PREFIX} M6e-Anchor Focused Gate Eval

This directory contains focused gate eval outputs for ${CANDIDATE_LABEL_PREFIX} against M6e step4000.
Do not delete while the report or promotion decision references these files.
EOF

CHECKPOINT_SPECS=(
  "m6e_step4000|${M6E_TRAIN_RUN}/bm25sae_stagea_step4000.pt"
  "${CANDIDATE_LABEL_PREFIX}_step3000|${M7C_TRAIN_RUN}/bm25sae_stagea_step3000.pt"
  "${CANDIDATE_LABEL_PREFIX}_step4000|${M7C_TRAIN_RUN}/bm25sae_stagea_step4000.pt"
  "${CANDIDATE_LABEL_PREFIX}_step5000|${M7C_TRAIN_RUN}/bm25sae_stagea_step5000.pt"
  "${CANDIDATE_LABEL_PREFIX}_step5500|${M7C_TRAIN_RUN}/bm25sae_stagea_step5500.pt"
  "${CANDIDATE_LABEL_PREFIX}_step7000|${M7C_TRAIN_RUN}/bm25sae_stagea_step7000.pt"
  "${CANDIDATE_LABEL_PREFIX}_step7500|${M7C_TRAIN_RUN}/bm25sae_stagea_step7500.pt"
  "${CANDIDATE_LABEL_PREFIX}_step8500|${M7C_TRAIN_RUN}/bm25sae_stagea_step8500.pt"
  "${CANDIDATE_LABEL_PREFIX}_step9000|${M7C_TRAIN_RUN}/bm25sae_stagea_step9000.pt"
  "${CANDIDATE_LABEL_PREFIX}_step10000|${M7C_TRAIN_RUN}/bm25sae_stagea_step10000.pt"
)
ROOT_SPECS=(
  "qa_heldout|${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2"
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
candidate_label_prefix = os.environ.get('CANDIDATE_LABEL_PREFIX', 'm7c')
rows = []
for path in sorted((root / 'evals').glob('*.json')):
    ckpt, surface = path.stem.split('__', 1)
    payload = json.load(open(path, encoding='utf-8'))
    all_group = payload['groups']['all']
    metrics = all_group.get('sae_model') or {}
    rows.append({
        'checkpoint_label': ckpt,
        'surface': surface,
        'rows': all_group['rows'],
        'hit@100': metrics.get('hit@100'),
        'hit@50': metrics.get('hit@50'),
        'hit@20': metrics.get('hit@20'),
        'hit@10': metrics.get('hit@10'),
        'hit@1': metrics.get('hit@1'),
        'mrr@20': metrics.get('mrr@20'),
        'mrr@10': metrics.get('mrr@10'),
        'path': str(path),
    })

by_label = {}
for row in rows:
    by_label.setdefault(row['checkpoint_label'], {})[row['surface']] = row

anchor = by_label['m6e_step4000']
anchor_avg = {
    metric: sum(anchor[s][metric] for s in ('qa_heldout', 'mix_dev_fullold')) / 2.0
    for metric in ('hit@100', 'hit@50', 'mrr@20')
}

comparison = []
for label, surfaces in sorted(by_label.items()):
    if not label.startswith(f'{candidate_label_prefix}_'):
        continue
    item = {'checkpoint_label': label}
    for surface in ('qa_heldout', 'mix_dev_fullold'):
        row = surfaces[surface]
        base = anchor[surface]
        for metric in ('hit@100', 'hit@50', 'mrr@20'):
            item[f'{surface}_{metric}'] = row[metric]
            item[f'{surface}_delta_{metric}'] = row[metric] - base[metric]
    for metric in ('hit@100', 'hit@50', 'mrr@20'):
        avg = sum(surfaces[s][metric] for s in ('qa_heldout', 'mix_dev_fullold')) / 2.0
        item[f'avg_{metric}'] = avg
        item[f'avg_delta_{metric}'] = avg - anchor_avg[metric]
    item['m6e_promotion_gate'] = (
        item['avg_delta_hit@100'] > 0.0
        and item['qa_heldout_delta_hit@100'] >= 0.0
        and item['mix_dev_fullold_delta_hit@100'] >= 0.0
        and item['qa_heldout_delta_hit@50'] >= 0.0
        and item['mix_dev_fullold_delta_hit@50'] >= 0.0
    )
    comparison.append(item)

summary = {
    'anchor': 'm6e_step4000',
    'anchor_avg': anchor_avg,
    'gate_surfaces': ['qa_heldout', 'mix_dev_fullold'],
    'hard_gate': (
        'avg hit@100 > M6E step4000 and per-surface hit@100/hit@50 '
        'must be >= M6E step4000'
    ),
    'rows': rows,
    'comparison_vs_m6e_step4000': comparison,
    'passed_m6e_promotion_gate': [
        item['checkpoint_label'] for item in comparison if item['m6e_promotion_gate']
    ],
    'best_avg_hit100': max(comparison, key=lambda item: item['avg_hit@100']) if comparison else None,
    'best_avg_hit50': max(comparison, key=lambda item: item['avg_hit@50']) if comparison else None,
    'best_avg_mrr20': max(comparison, key=lambda item: item['avg_mrr@20']) if comparison else None,
}
(root / 'm6e_anchor_focused_summary.json').write_text(
    json.dumps(summary, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({
    'summary': str(root / 'm6e_anchor_focused_summary.json'),
    'passed_m6e_promotion_gate': summary['passed_m6e_promotion_gate'],
    'best_avg_hit100': summary['best_avg_hit100'],
}, sort_keys=True))
PY

echo "==== QA ${CANDIDATE_LABEL_PREFIX} M6e-anchor focused gate eval done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
QA_DATA_ROOT='${QA_DATA_ROOT}' M1B_DATA_ROOT='${M1B_DATA_ROOT}' \
M6E_TRAIN_RUN='${M6E_TRAIN_RUN}' M7C_TRAIN_RUN='${M7C_TRAIN_RUN}' \
OUTPUT_ROOT='${OUTPUT_ROOT}' IMAGE='${IMAGE}' SESSION='${SESSION}' \
LOG_PATH='${LOG_PATH}' EVAL_BATCH_SIZE='${EVAL_BATCH_SIZE}' FORCE='${FORCE}' \
CANDIDATE_LABEL_PREFIX='${CANDIDATE_LABEL_PREFIX}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
