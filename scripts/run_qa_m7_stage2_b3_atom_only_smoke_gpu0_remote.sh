#!/usr/bin/env bash
set -Eeuo pipefail

# Qa M7 Stage2 B3 atom-only rerank smoke on B400 budgeted union roots.
# Eval-only. Does not train and does not modify checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
BUDGETED_ROOT="${BUDGETED_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-budgeted-union-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b3-atom-only-smoke-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

M6E_CHECKPOINT="${M6E_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
M7F_CHECKPOINT="${M7F_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1/bm25sae_stagea_step5000.pt}"
M7I_CHECKPOINT="${M7I_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt}"

SESSION="${SESSION:-ii42_qa_m7_stage2_b3_atom_only_smoke_gpu0_v1}"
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
  "${DIFFSAE_DIR}/src/diffsae/__init__.py" \
  "${M6E_CHECKPOINT}" \
  "${M7F_CHECKPOINT}" \
  "${M7I_CHECKPOINT}" \
  "${BUDGETED_ROOT}/candidate_roots/qa_heldout/B400/candidate_rows.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B400/candidate_rows.jsonl" \
  "${BUDGETED_ROOT}/budgeted_union_summary.json"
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
  BUDGETED_ROOT="${BUDGETED_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  IMAGE="${IMAGE}" \
  M6E_CHECKPOINT="${M6E_CHECKPOINT}" \
  M7F_CHECKPOINT="${M7F_CHECKPOINT}" \
  M7I_CHECKPOINT="${M7I_CHECKPOINT}" \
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

echo "==== QA M7 Stage2 B3 atom-only smoke start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "budgeted_root=${BUDGETED_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}/evals"
cat >"${OUTPUT_ROOT}/EVAL_DO_NOT_DELETE.md" <<EOF
# QA M7 Stage2 B3 Atom-Only Smoke

This directory contains eval-only checkpoint scoring on B400 budgeted-union
candidate roots. It does not contain training output.
EOF

CHECKPOINT_SPECS=(
  "m6e|${M6E_CHECKPOINT}"
  "m7f|${M7F_CHECKPOINT}"
  "m7i|${M7I_CHECKPOINT}"
)
ROOT_SPECS=(
  "qa_heldout_B400|${BUDGETED_ROOT}/candidate_roots/qa_heldout/B400"
  "mix_dev_fullold_B400|${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B400"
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
      --candidate-k 400 \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      --device cuda \
      --matmul-precision high \
      --indexed-doc-bank \
      --profile-name "${ckpt_label}:${root_label}" \
      --include-substring "qa_m7_stage2_budgeted_union"
}

for ckpt_spec in "${CHECKPOINT_SPECS[@]}"; do
  IFS='|' read -r ckpt_label checkpoint <<<"${ckpt_spec}"
  for root_spec in "${ROOT_SPECS[@]}"; do
    IFS='|' read -r root_label candidate_root <<<"${root_spec}"
    echo "eval checkpoint=${ckpt_label} root=${root_label}"
    run_eval "${ckpt_label}" "${checkpoint}" "${root_label}" "${candidate_root}"
  done
done

python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ['OUTPUT_ROOT'])
budgeted_root = Path(os.environ['BUDGETED_ROOT'])
budget_summary = json.load(open(budgeted_root / 'budgeted_union_summary.json', encoding='utf-8'))
pool = {
    surface: payload['budgets']['B400']
    for surface, payload in budget_summary['surfaces'].items()
}
rows = []
for path in sorted((root / 'evals').glob('*.json')):
    ckpt, surface = path.stem.split('__', 1)
    surface_key = surface.removesuffix('_B400')
    payload = json.load(open(path, encoding='utf-8'))
    all_group = payload['groups']['all']
    row = {
        'checkpoint_label': ckpt,
        'surface': surface,
        'surface_key': surface_key,
        'path': str(path),
        'pool_hit@400': pool.get(surface_key, {}).get('hit@400'),
        'pool_rows_with_positive': pool.get(surface_key, {}).get('rows_with_positive'),
        'eval_rows': all_group['rows'],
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

summary = {
    'budgeted_root': str(budgeted_root),
    'candidate_budget': 400,
    'output_root': str(root),
    'rows': rows,
    'by_surface': by_surface,
}
(root / 'eval_summary.json').write_text(
    json.dumps(summary, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({
    'summary': str(root / 'eval_summary.json'),
    'evals': len(rows),
}, sort_keys=True))
PY

echo "==== QA M7 Stage2 B3 atom-only smoke done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
RUNS_ROOT='${RUNS_ROOT}' BUDGETED_ROOT='${BUDGETED_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' \
IMAGE='${IMAGE}' M6E_CHECKPOINT='${M6E_CHECKPOINT}' M7F_CHECKPOINT='${M7F_CHECKPOINT}' \
M7I_CHECKPOINT='${M7I_CHECKPOINT}' SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' \
EVAL_BATCH_SIZE='${EVAL_BATCH_SIZE}' FORCE='${FORCE}' bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
