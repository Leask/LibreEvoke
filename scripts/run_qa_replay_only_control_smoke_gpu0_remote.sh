#!/usr/bin/env bash
set -Eeuo pipefail

# Replay-only continuation control for QA missing-family analysis.
#
# This checks whether the recent qa_heldout regressions come from the
# continuation recipe itself. It trains from simple_c6 on sampled old QA replay
# rows only, using row counts that match the prior missing-family mix-replay
# smoke totals.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
MECHANISM_DATA_ROOT="${MECHANISM_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-missing-family-mechanism-smoke-v1/data}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-qa-replay-only-control-smoke-v1}"
CHECKPOINT="${CHECKPOINT:-${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

OLD_TRAIN_ROOT="${OLD_TRAIN_ROOT:-${QA_DATA_ROOT}/qa_train_root_v2}"
OLD_DEV_ROOT="${OLD_DEV_ROOT:-${QA_DATA_ROOT}/qa_dev_proxy_v2}"
QA_DEV_ROOT="${QA_DEV_ROOT:-${QA_DATA_ROOT}/qa_dev_proxy_v2}"
QA_HELDOUT_ROOT="${QA_HELDOUT_ROOT:-${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2}"
MISSING_DEV_ROOT="${MISSING_DEV_ROOT:-${MECHANISM_DATA_ROOT}/candidate_roots/dev}"

CONTROL_SPECS="${CONTROL_SPECS:-old3360:3360:1120 old1680:1680:560 old1008:1008:336 old672:672:224}"
SESSION="${SESSION:-ii42_qa_replay_only_control_smoke_gpu0_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
LR="${LR:-2.0e-6}"
CANDIDATE_K="${CANDIDATE_K:-100}"
QA_CANDIDATE_K="${QA_CANDIDATE_K:-160}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-96}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
SEED="${SEED:-42625}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${RUN_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${RUN_ROOT}/replay_only_control_summary.json'"; then
    echo "completed output exists: ${RUN_ROOT}/replay_only_control_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_replay_only_candidate_roots.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_mix_replay_candidate_roots.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \
  "${REPO_ROOT}/scripts/research_sae_q2_eval_checkpoint_groups.py" \
  "${CHECKPOINT}" \
  "${OLD_TRAIN_ROOT}/candidate_rows.jsonl" \
  "${OLD_TRAIN_ROOT}/queries.jsonl" \
  "${OLD_TRAIN_ROOT}/documents.jsonl" \
  "${OLD_TRAIN_ROOT}/quality_qrels.json" \
  "${OLD_DEV_ROOT}/candidate_rows.jsonl" \
  "${OLD_DEV_ROOT}/queries.jsonl" \
  "${OLD_DEV_ROOT}/documents.jsonl" \
  "${OLD_DEV_ROOT}/quality_qrels.json" \
  "${QA_DEV_ROOT}/candidate_rows.jsonl" \
  "${QA_HELDOUT_ROOT}/candidate_rows.jsonl" \
  "${MISSING_DEV_ROOT}/candidate_rows.jsonl" \
  "${MISSING_DEV_ROOT}/queries.jsonl" \
  "${MISSING_DEV_ROOT}/documents.jsonl" \
  "${MISSING_DEV_ROOT}/quality_qrels.json"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

HOST_SCRIPT_CONTENT=$(cat <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA replay-only continuation control start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "run_root=${RUN_ROOT}"
echo "checkpoint=${CHECKPOINT}"
echo "old_train_root=${OLD_TRAIN_ROOT}"
echo "old_dev_root=${OLD_DEV_ROOT}"
echo "qa_dev_root=${QA_DEV_ROOT}"
echo "qa_heldout_root=${QA_HELDOUT_ROOT}"
echo "missing_dev_root=${MISSING_DEV_ROOT}"
echo "control_specs=${CONTROL_SPECS}"
echo "steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "candidate_k=${CANDIDATE_K} qa_candidate_k=${QA_CANDIDATE_K} qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${RUN_ROOT}/data" "${RUN_ROOT}/eval_candidate"
cat >"${RUN_ROOT}/REPLAY_ONLY_CONTROL_DO_NOT_DELETE.md" <<'EOF'
# QA Replay-Only Continuation Control

This directory contains generated replay-only candidate roots, checkpoints, and
evaluation outputs for diagnosing whether QA continuation training itself
damages heldout surfaces.

Do not delete while the Qa missing-family analysis is active.
EOF

build_replay_root() {
  local label="$1"
  local rows="$2"
  local split="$3"
  local old_root="$4"
  local output_root="$5"
  if [[ -s "${output_root}/replay_only_summary.json" && "${FORCE}" != "1" ]]; then
    echo "skip existing replay root ${output_root}"
    return
  fi
  python3 "${REPO_ROOT}/scripts/research_sae_qa_replay_only_candidate_roots.py" \
    --old-root "${old_root}" \
    --output-root "${output_root}" \
    --rows "${rows}" \
    --seed "${SEED}" \
    --split "${split}" \
    --note "qa replay-only continuation control ${label} ${split}"
}

eval_candidate_checkpoint() {
  local checkpoint="$1"
  local candidate_root="$2"
  local output="$3"
  local candidate_k="$4"
  local profile="$5"
  shift 5
  local include_args=("$@")
  if [[ -s "${output}" && "${FORCE}" != "1" ]]; then
    echo "skip existing candidate eval ${output}"
    return
  fi
  local container="${SESSION}_eval_${profile}"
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
      --candidate-k "${candidate_k}" \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      --device cuda \
      --matmul-precision high \
      --indexed-doc-bank \
      --profile-name "${profile}" \
      "${include_args[@]}"
}

train_control() {
  local label="$1"
  local train_root="${RUN_ROOT}/data/${label}/train"
  local dev_root="${RUN_ROOT}/data/${label}/dev"
  local output_dir="${RUN_ROOT}/train_${label}"
  if [[ -s "${output_dir}/bm25sae_stageb_best.pt" && "${FORCE}" != "1" ]]; then
    echo "skip existing train ${label}: ${output_dir}"
    return
  fi
  local container="${SESSION}_train_${label}"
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
    python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
      --train-root "${train_root}" \
      --eval-root "${dev_root}" \
      --init-checkpoint "${CHECKPOINT}" \
      --run-name "ii42-qa-replay-only-control-${label}-v1" \
      --checkpoint-id "ii42-qa-replay-only-control-${label}-v1" \
      --output-dir "${output_dir}" \
      --candidate-k "${CANDIDATE_K}" \
      --n-features 16384 \
      --feature-k "${DOC_FEATURE_K}" \
      --query-feature-k "${QUERY_FEATURE_K}" \
      --doc-feature-k "${DOC_FEATURE_K}" \
      --steps "${TRAIN_STEPS}" \
      --st-after 1 \
      --batch-size "${TRAIN_BATCH_SIZE}" \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      --lr "${LR}" \
      --device cuda \
      --amp-dtype bf16 \
      --matmul-precision high \
      --optimizer-fused auto \
      --torch-compile off \
      --fusion-normalize-sae \
      --freeze-fusion-scales \
      --initial-sae-scale 1.0 \
      --initial-bm25-scale 0.45 \
      --fusion-bm25-mode additive \
      --primary-loss-score final \
      --selection-score final \
      --sae-score-mode sparse_dot \
      --sparse-dot-idf-mode none \
      --sparse-dot-idf-gamma 0.0 \
      --latent-bm25-idf-source auto \
      --loss-recall 0.0 \
      --loss-single-ce 0.0 \
      --loss-multi-ce 1.0 \
      --loss-teacher-kl 0.0 \
      --loss-teacher-rank-pairwise 0.0 \
      --loss-teacher-positive-ce 0.0 \
      --loss-row-pairwise-preference 0.0 \
      --loss-old-only-pairwise 0.0 \
      --loss-complement 0.0 \
      --loss-final-hard-pairwise 0.0 \
      --loss-sae-hard-pairwise 0.0 \
      --loss-final-graded-pairwise 0.0 \
      --loss-sae-graded-pairwise 0.0 \
      --loss-final-bm25-noharm 0.0 \
      --loss-sae-bm25-noharm 0.0 \
      --loss-reconstruction 0.0 \
      --loss-k-budget 0.0 \
      --loss-scale-regularization 0.0 \
      --loss-high-df-regularization 0.0 \
      --selection-hit-k 20 \
      --selection-hit-weight 1.3 \
      --selection-mrr-weight 0.8 \
      --selection-scale-drift-weight 0.0 \
      --eval-every "${TRAIN_EVAL_EVERY}" \
      --save-checkpoint-steps "${TRAIN_SAVE_STEPS}" \
      --no-initial-eval \
      --seed "${SEED}" \
      --indexed-doc-bank \
      --checkpoint-prefix bm25sae_stageb \
      --summary-filename bm25sae_stageb_summary.json \
      --checkpoint-stage qa_replay_only_control_smoke \
      --lineage "simple_c6 continuation on sampled qa_train_root_v2 replay only; continuation-damage diagnostic" \
      --experiment-stage "Qa-replay-only-control-smoke" \
      --stage-b-rows-label "qa-replay-only-control-${label}"
}

for spec in ${CONTROL_SPECS}; do
  label="${spec%%:*}"
  rest="${spec#*:}"
  train_rows="${rest%%:*}"
  dev_rows="${rest#*:}"
  build_replay_root "${label}" "${train_rows}" train "${OLD_TRAIN_ROOT}" "${RUN_ROOT}/data/${label}/train"
  build_replay_root "${label}" "${dev_rows}" dev "${OLD_DEV_ROOT}" "${RUN_ROOT}/data/${label}/dev"
done

eval_candidate_checkpoint "${CHECKPOINT}" "${QA_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/simple_c6_qa_dev.json" "${QA_CANDIDATE_K}" simple_c6_qa_dev --include-substring family:
eval_candidate_checkpoint "${CHECKPOINT}" "${QA_HELDOUT_ROOT}" "${RUN_ROOT}/eval_candidate/simple_c6_qa_heldout.json" "${QA_CANDIDATE_K}" simple_c6_qa_heldout --include-substring family:
eval_candidate_checkpoint "${CHECKPOINT}" "${MISSING_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/simple_c6_missing_dev.json" "${CANDIDATE_K}" simple_c6_missing_dev

for spec in ${CONTROL_SPECS}; do
  label="${spec%%:*}"
  train_control "${label}"
  best_checkpoint="${RUN_ROOT}/train_${label}/bm25sae_stageb_best.pt"
  if [[ ! -s "${best_checkpoint}" ]]; then
    echo "missing trained checkpoint: ${best_checkpoint}" >&2
    exit 1
  fi
  eval_candidate_checkpoint "${CHECKPOINT}" "${RUN_ROOT}/data/${label}/dev" "${RUN_ROOT}/eval_candidate/simple_c6_${label}_replay_dev.json" "${CANDIDATE_K}" "simple_c6_${label}_replay_dev" --include-substring replay_only
  eval_candidate_checkpoint "${best_checkpoint}" "${RUN_ROOT}/data/${label}/dev" "${RUN_ROOT}/eval_candidate/${label}_replay_dev.json" "${CANDIDATE_K}" "${label}_replay_dev" --include-substring replay_only
  eval_candidate_checkpoint "${best_checkpoint}" "${QA_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_qa_dev.json" "${QA_CANDIDATE_K}" "${label}_qa_dev" --include-substring family:
  eval_candidate_checkpoint "${best_checkpoint}" "${QA_HELDOUT_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_qa_heldout.json" "${QA_CANDIDATE_K}" "${label}_qa_heldout" --include-substring family:
  eval_candidate_checkpoint "${best_checkpoint}" "${MISSING_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_missing_dev.json" "${CANDIDATE_K}" "${label}_missing_dev"
done

python3 - <<'PY'
import json
import os
from pathlib import Path

run_root = Path(os.environ['RUN_ROOT'])
control_specs = []
for item in os.environ['CONTROL_SPECS'].split():
    label, train_rows, dev_rows = item.split(':', 2)
    control_specs.append((label, int(train_rows), int(dev_rows)))

metrics = ['mrr@10', 'mrr@20', 'hit@10', 'hit@20']
surfaces = ['sae_model', 'bm25_sae_model']

def load_candidate(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))['groups']

def metric_delta(new: dict, base: dict) -> dict:
    out = {}
    for surface in surfaces:
        out[surface] = {
            metric: (
                float(new['all'][surface][metric])
                - float(base['all'][surface][metric])
            )
            for metric in metrics
        }
    return out

base_dev = load_candidate(run_root / 'eval_candidate' / 'simple_c6_qa_dev.json')
base_heldout = load_candidate(run_root / 'eval_candidate' / 'simple_c6_qa_heldout.json')
base_missing_dev = load_candidate(run_root / 'eval_candidate' / 'simple_c6_missing_dev.json')

report = {
    'checkpoint_baseline': os.environ['CHECKPOINT'],
    'candidate_k': int(os.environ['CANDIDATE_K']),
    'qa_candidate_k': int(os.environ['QA_CANDIDATE_K']),
    'control_specs': {
        label: {'train_rows': train_rows, 'dev_rows': dev_rows}
        for label, train_rows, dev_rows in control_specs
    },
    'run_root': str(run_root),
    'controls': {},
}

for label, train_rows, dev_rows in control_specs:
    entry = {
        'train_rows_requested': train_rows,
        'dev_rows_requested': dev_rows,
        'train_summary': json.loads(
            (run_root / 'data' / label / 'train' / 'replay_only_summary.json').read_text(
                encoding='utf-8',
            ),
        ),
        'dev_summary': json.loads(
            (run_root / 'data' / label / 'dev' / 'replay_only_summary.json').read_text(
                encoding='utf-8',
            ),
        ),
        'qa_dev_delta': metric_delta(
            load_candidate(run_root / 'eval_candidate' / f'{label}_qa_dev.json'),
            base_dev,
        ),
        'qa_heldout_delta': metric_delta(
            load_candidate(run_root / 'eval_candidate' / f'{label}_qa_heldout.json'),
            base_heldout,
        ),
        'missing_dev_delta': metric_delta(
            load_candidate(run_root / 'eval_candidate' / f'{label}_missing_dev.json'),
            base_missing_dev,
        ),
        'replay_dev_delta': metric_delta(
            load_candidate(run_root / 'eval_candidate' / f'{label}_replay_dev.json'),
            load_candidate(run_root / 'eval_candidate' / f'simple_c6_{label}_replay_dev.json'),
        ),
    }
    report['controls'][label] = entry

summary_path = run_root / 'replay_only_control_summary.json'
summary_path.write_text(
    json.dumps(report, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({'summary': str(summary_path), 'controls': sorted(report['controls'])}, sort_keys=True))
PY

echo "==== QA replay-only continuation control done $(date -Is) ===="
SCRIPT
)

printf '%s\n' "${HOST_SCRIPT_CONTENT}" | ssh "${REMOTE_HOST}" "cat > '${HOST_SCRIPT}' && chmod +x '${HOST_SCRIPT}'"

remote_cmd=(
  env
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "DIFFSAE_DIR=${DIFFSAE_DIR}"
  "RUNS_ROOT=${RUNS_ROOT}"
  "QA_DATA_ROOT=${QA_DATA_ROOT}"
  "MECHANISM_DATA_ROOT=${MECHANISM_DATA_ROOT}"
  "RUN_ROOT=${RUN_ROOT}"
  "CHECKPOINT=${CHECKPOINT}"
  "IMAGE=${IMAGE}"
  "OLD_TRAIN_ROOT=${OLD_TRAIN_ROOT}"
  "OLD_DEV_ROOT=${OLD_DEV_ROOT}"
  "QA_DEV_ROOT=${QA_DEV_ROOT}"
  "QA_HELDOUT_ROOT=${QA_HELDOUT_ROOT}"
  "MISSING_DEV_ROOT=${MISSING_DEV_ROOT}"
  "CONTROL_SPECS=${CONTROL_SPECS}"
  "SESSION=${SESSION}"
  "FORCE=${FORCE}"
  "TRAIN_STEPS=${TRAIN_STEPS}"
  "TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}"
  "TRAIN_EVAL_EVERY=${TRAIN_EVAL_EVERY}"
  "TRAIN_SAVE_STEPS=${TRAIN_SAVE_STEPS}"
  "LR=${LR}"
  "CANDIDATE_K=${CANDIDATE_K}"
  "QA_CANDIDATE_K=${QA_CANDIDATE_K}"
  "QUERY_FEATURE_K=${QUERY_FEATURE_K}"
  "DOC_FEATURE_K=${DOC_FEATURE_K}"
  "EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE}"
  "SEED=${SEED}"
  bash "${HOST_SCRIPT}"
)
printf -v tmux_command '%q ' "${remote_cmd[@]}"
tmux_command="${tmux_command}2>&1 | tee $(printf '%q' "${LOG_PATH}")"

ssh "${REMOTE_HOST}" "tmux new-session -d -s '${SESSION}' ${tmux_command@Q}"
PID="$(ssh "${REMOTE_HOST}" "tmux list-panes -t '${SESSION}' -F '#{pane_pid}' | head -n 1")"
echo "started ${SESSION}"
echo "pid=${PID}"
echo "log=${LOG_PATH}"
echo "output=${RUN_ROOT}"
echo "host_script=${HOST_SCRIPT}"
