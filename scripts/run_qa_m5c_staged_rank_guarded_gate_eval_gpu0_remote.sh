#!/usr/bin/env bash
set -Eeuo pipefail

# Gate eval for M5c staged-rank guarded continuation checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
M1B_DATA_ROOT="${M1B_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1}"
M1B_TRAIN_RUN="${M1B_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-q128d256-b6000-v1}"
M3C_CONT_TRAIN_RUN="${M3C_CONT_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m3c-rankneutral-top100-continue-q128d256-s6000-b10000-lr2e5-v1}"
M5B_TRAIN_RUN="${M5B_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1}"
M5C_TRAIN_RUN="${M5C_TRAIN_RUN:-${RUNS_ROOT}/ii42-qa-m5c-staged-rank-guarded-continue-q128d256-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m5c-staged-rank-guarded-gate-eval-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
CHECKPOINT_PREFIX="${CHECKPOINT_PREFIX:-m5c_staged}"

SESSION="${SESSION:-ii42_qa_m5c_staged_rank_guarded_gate_eval_gpu0_v1}"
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
  "${M1B_TRAIN_RUN}/bm25sae_stagea_step3000.pt" \
  "${M1B_TRAIN_RUN}/bm25sae_stagea_step6000.pt" \
  "${M3C_CONT_TRAIN_RUN}/bm25sae_stagea_step9500.pt" \
  "${M5B_TRAIN_RUN}/bm25sae_stagea_step9000.pt" \
  "${M5C_TRAIN_RUN}/bm25sae_stagea_step9500.pt" \
  "${M5C_TRAIN_RUN}/bm25sae_stagea_step10000.pt" \
  "${M5C_TRAIN_RUN}/bm25sae_stagea_step10500.pt" \
  "${M5C_TRAIN_RUN}/bm25sae_stagea_step11000.pt" \
  "${M5C_TRAIN_RUN}/bm25sae_stagea_step11500.pt" \
  "${M5C_TRAIN_RUN}/bm25sae_stagea_step12000.pt" \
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
  RUNS_ROOT="${RUNS_ROOT}" \
  QA_DATA_ROOT="${QA_DATA_ROOT}" \
  M1B_DATA_ROOT="${M1B_DATA_ROOT}" \
  M1B_TRAIN_RUN="${M1B_TRAIN_RUN}" \
  M3C_CONT_TRAIN_RUN="${M3C_CONT_TRAIN_RUN}" \
  M5B_TRAIN_RUN="${M5B_TRAIN_RUN}" \
  M5C_TRAIN_RUN="${M5C_TRAIN_RUN}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  IMAGE="${IMAGE}" \
  CHECKPOINT_PREFIX="${CHECKPOINT_PREFIX}" \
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

echo "==== QA M5c staged gate eval start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "m5c_train_run=${M5C_TRAIN_RUN}"
echo "m5b_anchor=${M5B_TRAIN_RUN}/bm25sae_stagea_step9000.pt"
echo "checkpoint_prefix=${CHECKPOINT_PREFIX}"
echo "output_root=${OUTPUT_ROOT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}/evals"
cat >"${OUTPUT_ROOT}/EVAL_DO_NOT_DELETE.md" <<EOF
# QA M5c Staged Rank-Guarded Gate Eval

This directory contains gate eval outputs for QA M5c staged-rank checkpoints.
Do not delete while the report or promotion decision references these files.
EOF

CHECKPOINT_SPECS=(
  "m1b_step3000|${M1B_TRAIN_RUN}/bm25sae_stagea_step3000.pt"
  "m1b_step6000|${M1B_TRAIN_RUN}/bm25sae_stagea_step6000.pt"
  "m3c_cont_step9500|${M3C_CONT_TRAIN_RUN}/bm25sae_stagea_step9500.pt"
  "m5b_recall_memory_step9000|${M5B_TRAIN_RUN}/bm25sae_stagea_step9000.pt"
  "${CHECKPOINT_PREFIX}_step9500|${M5C_TRAIN_RUN}/bm25sae_stagea_step9500.pt"
  "${CHECKPOINT_PREFIX}_step10000|${M5C_TRAIN_RUN}/bm25sae_stagea_step10000.pt"
  "${CHECKPOINT_PREFIX}_step10500|${M5C_TRAIN_RUN}/bm25sae_stagea_step10500.pt"
  "${CHECKPOINT_PREFIX}_step11000|${M5C_TRAIN_RUN}/bm25sae_stagea_step11000.pt"
  "${CHECKPOINT_PREFIX}_step11500|${M5C_TRAIN_RUN}/bm25sae_stagea_step11500.pt"
  "${CHECKPOINT_PREFIX}_step12000|${M5C_TRAIN_RUN}/bm25sae_stagea_step12000.pt"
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
prefix = os.environ.get('CHECKPOINT_PREFIX', 'm5c_staged')
rows = []
for path in sorted((root / 'evals').glob('*.json')):
    ckpt, surface = path.stem.split('__', 1)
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
        for metric in (
            'mrr@20', 'mrr@10', 'hit@100', 'hit@50',
            'hit@20', 'hit@10', 'hit@5', 'hit@1',
        ):
            row[f'{scorer}.{metric}'] = metrics.get(metric)
    rows.append(row)

by_surface = {}
for row in rows:
    by_surface.setdefault(row['surface'], {})[row['checkpoint_label']] = row

delta_rows = []
baselines = (
    'm1b_step3000',
    'm1b_step6000',
    'm3c_cont_step9500',
    'm5b_recall_memory_step9000',
)
for baseline_label in baselines:
    for surface, ckpts in sorted(by_surface.items()):
        baseline = ckpts.get(baseline_label)
        if not baseline:
            continue
        for label, row in sorted(ckpts.items()):
            if not label.startswith(prefix):
                continue
            delta = {
                'baseline': baseline_label,
                'checkpoint_label': label,
                'surface': surface,
                'rows': row['rows'],
            }
            for metric in ('hit@100', 'hit@50', 'hit@20', 'hit@1', 'mrr@20'):
                key = f'sae_model.{metric}'
                value = row.get(key)
                base = baseline.get(key)
                delta[f'delta_{metric}'] = (
                    value - base
                    if value is not None and base is not None
                    else None
                )
            delta_rows.append(delta)

gate = {}
for label in sorted({row['checkpoint_label'] for row in rows if row['checkpoint_label'].startswith(prefix)}):
    surfaces = [
        item for item in delta_rows
        if item['baseline'] == 'm1b_step3000'
        and item['checkpoint_label'] == label
    ]
    phase1_surfaces = [
        item for item in delta_rows
        if item['baseline'] == 'm5b_recall_memory_step9000'
        and item['checkpoint_label'] == label
    ]
    gate[label] = {
        'strict_hit100_hit50_noharm_vs_m1b_step3000': all(
            (item['delta_hit@100'] is not None and item['delta_hit@100'] >= 0.0)
            and (item['delta_hit@50'] is not None and item['delta_hit@50'] >= 0.0)
            for item in surfaces
        ) and len(surfaces) == 2,
        'phase1_hit100_noharm_vs_m5b_step9000': all(
            item['delta_hit@100'] is not None and item['delta_hit@100'] >= 0.0
            for item in phase1_surfaces
        ) and len(phase1_surfaces) == 2,
        'surfaces': surfaces,
        'phase1_surfaces': phase1_surfaces,
    }

gate_key = f'{prefix}_gate'
summary = {
    'output_root': str(root),
    'baselines': list(baselines),
    'promotion_baseline': 'm1b_step3000',
    'previous_m3c_anchor': 'm3c_cont_step9500',
    'phase1_anchor': 'm5b_recall_memory_step9000',
    'gate_surfaces': ['qa_heldout', 'mix_dev_fullold'],
    'hard_gate': 'sae_model.hit@100 and hit@50 must be >= m1b_step3000 on both gate surfaces',
    'phase1_guardrail': 'M5c hit@100 should not drop below M5b step9000 on both gate surfaces',
    'rows': rows,
    'deltas': delta_rows,
    gate_key: gate,
    'by_surface': by_surface,
}
(root / 'eval_summary.json').write_text(
    json.dumps(summary, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({
    'summary': str(root / 'eval_summary.json'),
    'evals': len(rows),
    f'{prefix}_hard_gate_passed': [
        key for key, value in gate.items()
        if value['strict_hit100_hit50_noharm_vs_m1b_step3000']
    ],
    f'{prefix}_phase1_hit100_noharm_passed': [
        key for key, value in gate.items()
        if value['phase1_hit100_noharm_vs_m5b_step9000']
    ],
}, sort_keys=True))
PY

echo "==== QA M5c staged gate eval done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
RUNS_ROOT='${RUNS_ROOT}' QA_DATA_ROOT='${QA_DATA_ROOT}' M1B_DATA_ROOT='${M1B_DATA_ROOT}' \
M1B_TRAIN_RUN='${M1B_TRAIN_RUN}' M3C_CONT_TRAIN_RUN='${M3C_CONT_TRAIN_RUN}' \
M5B_TRAIN_RUN='${M5B_TRAIN_RUN}' M5C_TRAIN_RUN='${M5C_TRAIN_RUN}' \
OUTPUT_ROOT='${OUTPUT_ROOT}' IMAGE='${IMAGE}' CHECKPOINT_PREFIX='${CHECKPOINT_PREFIX}' \
SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' \
EVAL_BATCH_SIZE='${EVAL_BATCH_SIZE}' FORCE='${FORCE}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
