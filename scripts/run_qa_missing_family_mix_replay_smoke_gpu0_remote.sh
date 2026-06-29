#!/usr/bin/env bash
set -Eeuo pipefail

# Mix-replay smoke for QA missing-family data.
#
# This keeps the prior mechanism split as a diagnostic source only, then mixes
# its train rows with stratified replay sampled from qa_train_root_v2. The run
# checks whether replay can preserve qa_dev/qa_heldout candidate surfaces while
# retaining missing-family movement.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
MECHANISM_DATA_ROOT="${MECHANISM_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-missing-family-mechanism-smoke-v1/data}"
SOURCE_ROOT="${SOURCE_ROOT:-${RUNS_ROOT}/ii42-qa-missing-family-eval-smoke-simple-c6-v1/all-test}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-qa-missing-family-mix-replay-smoke-v1}"
CHECKPOINT="${CHECKPOINT:-${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

OLD_TRAIN_ROOT="${OLD_TRAIN_ROOT:-${QA_DATA_ROOT}/qa_train_root_v2}"
OLD_DEV_ROOT="${OLD_DEV_ROOT:-${QA_DATA_ROOT}/qa_dev_proxy_v2}"
QA_DEV_ROOT="${QA_DEV_ROOT:-${QA_DATA_ROOT}/qa_dev_proxy_v2}"
QA_HELDOUT_ROOT="${QA_HELDOUT_ROOT:-${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2}"
NEW_TRAIN_ROOT="${NEW_TRAIN_ROOT:-${MECHANISM_DATA_ROOT}/candidate_roots/train}"
NEW_DEV_ROOT="${NEW_DEV_ROOT:-${MECHANISM_DATA_ROOT}/candidate_roots/dev}"

RATIO_SPECS="${RATIO_SPECS:-r1_9:9 r1_4:4 r1_2:2 r1_1:1}"
DATASETS="${DATASETS:-trec-covid scidocs cqadupstack}"
SESSION="${SESSION:-ii42_qa_missing_family_mix_replay_smoke_gpu0_v1}"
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
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
FULL_EVAL_DOC_BATCH_SIZE="${FULL_EVAL_DOC_BATCH_SIZE:-2048}"
FULL_EVAL_QUERY_BATCH_SIZE="${FULL_EVAL_QUERY_BATCH_SIZE:-64}"
SEED="${SEED:-42625}"
RUN_TARGET_TEST_EVAL="${RUN_TARGET_TEST_EVAL:-1}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${RUN_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${RUN_ROOT}/mix_replay_candidate_summary.json'"; then
    echo "completed output exists: ${RUN_ROOT}/mix_replay_candidate_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_mix_replay_candidate_roots.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \
  "${REPO_ROOT}/scripts/research_sae_q2_eval_checkpoint_groups.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_checkpoint_scales.py" \
  "${CHECKPOINT}" \
  "${OLD_TRAIN_ROOT}/candidate_rows.jsonl" \
  "${OLD_DEV_ROOT}/candidate_rows.jsonl" \
  "${NEW_TRAIN_ROOT}/candidate_rows.jsonl" \
  "${NEW_DEV_ROOT}/candidate_rows.jsonl" \
  "${QA_DEV_ROOT}/candidate_rows.jsonl" \
  "${QA_HELDOUT_ROOT}/candidate_rows.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

HOST_SCRIPT_CONTENT=$(cat <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA missing-family mix-replay smoke start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "run_root=${RUN_ROOT}"
echo "checkpoint=${CHECKPOINT}"
echo "new_train_root=${NEW_TRAIN_ROOT}"
echo "old_train_root=${OLD_TRAIN_ROOT}"
echo "qa_dev_root=${QA_DEV_ROOT}"
echo "qa_heldout_root=${QA_HELDOUT_ROOT}"
echo "ratio_specs=${RATIO_SPECS}"
echo "steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "candidate_k=${CANDIDATE_K} qa_candidate_k=${QA_CANDIDATE_K} qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "run_target_test_eval=${RUN_TARGET_TEST_EVAL}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${RUN_ROOT}/data" "${RUN_ROOT}/eval_candidate" "${RUN_ROOT}/eval_target_test"
cat >"${RUN_ROOT}/MIX_REPLAY_SMOKE_DO_NOT_DELETE.md" <<'EOF'
# QA Missing-Family Mix-Replay Smoke

This directory contains generated candidate roots, checkpoints, and evaluation
outputs for missing-family mix-replay smoke experiments. The missing-family
source is the internal BEIR test-qrels mechanism split, so this run is
diagnostic only and is not an official BEIR test result.

Do not delete while the Qa missing-family analysis is active.
EOF

build_mix_root() {
  local label="$1"
  local old_rows_per_new="$2"
  local split="$3"
  local new_root="$4"
  local old_root="$5"
  local output_root="$6"
  if [[ -s "${output_root}/mix_replay_summary.json" && "${FORCE}" != "1" ]]; then
    echo "skip existing mix root ${output_root}"
    return
  fi
  python3 "${REPO_ROOT}/scripts/research_sae_qa_mix_replay_candidate_roots.py" \
    --new-root "${new_root}" \
    --old-root "${old_root}" \
    --output-root "${output_root}" \
    --old-rows-per-new "${old_rows_per_new}" \
    --seed "${SEED}" \
    --split "${split}" \
    --note "qa missing-family mix replay smoke ${label} ${split}"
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

train_ratio() {
  local label="$1"
  local old_rows_per_new="$2"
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
      --run-name "ii42-qa-missing-family-mix-replay-smoke-${label}-v1" \
      --checkpoint-id "ii42-qa-missing-family-mix-replay-smoke-${label}-v1" \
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
      --checkpoint-stage qa_missing_family_mix_replay_smoke \
      --lineage "simple_c6 continuation on missing-family mechanism split plus stratified qa_train_root_v2 replay; diagnostic only" \
      --experiment-stage "Qa-missing-family-mix-replay-smoke" \
      --stage-b-rows-label "missing-family-mechanism-plus-qa-replay-${label}"
}

eval_target_test_checkpoint() {
  local label="$1"
  local checkpoint="$2"
  if [[ "${RUN_TARGET_TEST_EVAL}" != "1" ]]; then
    return
  fi
  for dataset in ${DATASETS}; do
    local output_dir="${RUN_ROOT}/eval_target_test/${label}/${dataset}"
    if [[ -s "${output_dir}/m110_full_corpus_index_eval.json" && "${FORCE}" != "1" ]]; then
      echo "skip existing target eval ${label}/${dataset}"
      continue
    fi
    local corpus_root="${MECHANISM_DATA_ROOT}/full_corpus_splits/${dataset}/test"
    local source_dataset_root="${SOURCE_ROOT}/${dataset}"
    local container="${SESSION}_target_${label}_${dataset}"
    container="${container//[^A-Za-z0-9_]/_}"
    docker rm -f "${container}" >/dev/null 2>&1 || true
    docker run --rm \
      --name "${container}" \
      --gpus "device=0" \
      --shm-size 8g \
      --ipc=host \
      -e CUDA_VISIBLE_DEVICES=0 \
      -e NVIDIA_VISIBLE_DEVICES=0 \
      -e PYTHONUNBUFFERED=1 \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -v "${REPO_ROOT}:${REPO_ROOT}" \
      -v "${DIFFSAE_DIR}:${DIFFSAE_DIR}" \
      -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
      -w "${REPO_ROOT}" \
      "${IMAGE}" \
      bash -lc "
set -Eeuo pipefail
export PYTHONPATH='${REPO_ROOT}/scripts:${DIFFSAE_DIR}/src'
read SAE_WEIGHT BM25_WEIGHT < <(
  python3 scripts/research_sae_checkpoint_scales.py '${checkpoint}'
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
  --corpus-root '${corpus_root}' \
  --checkpoint '${checkpoint}' \
  --output-dir '${output_dir}' \
  --write-rankings \
  --bm25-cache '${source_dataset_root}/bm25_index_cache.pkl' \
  --score-fusion-sae-weight \"\$SAE_WEIGHT\" \
  --score-fusion-bm25-weight \"\$BM25_WEIGHT\" \
  --doc-active-k '${DOC_FEATURE_K}' \
  --query-active-k '${QUERY_FEATURE_K}' \
  --max-df-ratio '${MAX_DF_RATIO}' \
  --query-batch-size '${FULL_EVAL_QUERY_BATCH_SIZE}' \
  --doc-batch-size '${FULL_EVAL_DOC_BATCH_SIZE}' \
  --device cuda
"
  done
}

for spec in ${RATIO_SPECS}; do
  label="${spec%%:*}"
  old_rows_per_new="${spec#*:}"
  build_mix_root "${label}" "${old_rows_per_new}" train "${NEW_TRAIN_ROOT}" "${OLD_TRAIN_ROOT}" "${RUN_ROOT}/data/${label}/train"
  build_mix_root "${label}" "${old_rows_per_new}" dev "${NEW_DEV_ROOT}" "${OLD_DEV_ROOT}" "${RUN_ROOT}/data/${label}/dev"
done

eval_candidate_checkpoint "${CHECKPOINT}" "${QA_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/simple_c6_qa_dev.json" "${QA_CANDIDATE_K}" simple_c6_qa_dev --include-substring family:
eval_candidate_checkpoint "${CHECKPOINT}" "${QA_HELDOUT_ROOT}" "${RUN_ROOT}/eval_candidate/simple_c6_qa_heldout.json" "${QA_CANDIDATE_K}" simple_c6_qa_heldout --include-substring family:
eval_candidate_checkpoint "${CHECKPOINT}" "${NEW_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/simple_c6_missing_dev.json" "${CANDIDATE_K}" simple_c6_missing_dev

for spec in ${RATIO_SPECS}; do
  label="${spec%%:*}"
  old_rows_per_new="${spec#*:}"
  train_ratio "${label}" "${old_rows_per_new}"
  best_checkpoint="${RUN_ROOT}/train_${label}/bm25sae_stageb_best.pt"
  if [[ ! -s "${best_checkpoint}" ]]; then
    echo "missing trained checkpoint: ${best_checkpoint}" >&2
    exit 1
  fi
  eval_candidate_checkpoint "${best_checkpoint}" "${QA_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_qa_dev.json" "${QA_CANDIDATE_K}" "${label}_qa_dev" --include-substring family:
  eval_candidate_checkpoint "${best_checkpoint}" "${QA_HELDOUT_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_qa_heldout.json" "${QA_CANDIDATE_K}" "${label}_qa_heldout" --include-substring family:
  eval_candidate_checkpoint "${best_checkpoint}" "${NEW_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_missing_dev.json" "${CANDIDATE_K}" "${label}_missing_dev"
  eval_candidate_checkpoint "${CHECKPOINT}" "${RUN_ROOT}/data/${label}/dev" "${RUN_ROOT}/eval_candidate/simple_c6_${label}_mix_dev.json" "${CANDIDATE_K}" "simple_c6_${label}_mix_dev" --include-substring mix_new --include-substring mix_replay
  eval_candidate_checkpoint "${best_checkpoint}" "${RUN_ROOT}/data/${label}/dev" "${RUN_ROOT}/eval_candidate/${label}_mix_dev.json" "${CANDIDATE_K}" "${label}_mix_dev" --include-substring mix_new --include-substring mix_replay
  eval_target_test_checkpoint "${label}" "${best_checkpoint}"
done

python3 - <<'PY'
import json
import os
from pathlib import Path

run_root = Path(os.environ['RUN_ROOT'])
ratio_specs = [item.split(':', 1) for item in os.environ['RATIO_SPECS'].split()]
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

target_baseline = None
baseline_path = Path(os.environ['MECHANISM_DATA_ROOT']) / 'baseline_split_metrics.json'
if baseline_path.is_file():
    target_baseline = json.loads(baseline_path.read_text(encoding='utf-8'))

report = {
    'checkpoint_baseline': os.environ['CHECKPOINT'],
    'candidate_k': int(os.environ['CANDIDATE_K']),
    'qa_candidate_k': int(os.environ['QA_CANDIDATE_K']),
    'ratio_specs': dict(ratio_specs),
    'run_root': str(run_root),
    'ratios': {},
}

for label, old_rows_per_new in ratio_specs:
    entry = {
        'old_rows_per_new': float(old_rows_per_new),
        'train_summary': json.loads(
            (run_root / 'data' / label / 'train' / 'mix_replay_summary.json').read_text(
                encoding='utf-8',
            ),
        ),
        'dev_summary': json.loads(
            (run_root / 'data' / label / 'dev' / 'mix_replay_summary.json').read_text(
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
        'mix_dev_delta': metric_delta(
            load_candidate(run_root / 'eval_candidate' / f'{label}_mix_dev.json'),
            load_candidate(run_root / 'eval_candidate' / f'simple_c6_{label}_mix_dev.json'),
        ),
    }
    target_dir = run_root / 'eval_target_test' / label
    if target_baseline is not None and target_dir.is_dir():
        datasets = {}
        for path in sorted(target_dir.glob('*/m110_full_corpus_index_eval.json')):
            dataset = path.parent.name
            metrics_payload = json.loads(path.read_text(encoding='utf-8'))['metrics']
            baseline_payload = target_baseline[dataset]['test']
            dataset_delta = {}
            for surface in ['sae', 'bm25_sae_score_fusion', 'bm25_sae_rrf']:
                dataset_delta[surface] = {
                    metric: (
                        float(metrics_payload[surface][metric])
                        - float(baseline_payload[surface][metric])
                    )
                    for metric in ['ndcg@10', 'recall@20', 'recall@100', 'map@100', 'mrr@20']
                }
            datasets[dataset] = dataset_delta
        entry['target_test_delta_by_dataset'] = datasets
    report['ratios'][label] = entry

summary_path = run_root / 'mix_replay_candidate_summary.json'
summary_path.write_text(
    json.dumps(report, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({'summary': str(summary_path), 'ratios': sorted(report['ratios'])}, sort_keys=True))
PY

echo "==== QA missing-family mix-replay smoke done $(date -Is) ===="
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
  "SOURCE_ROOT=${SOURCE_ROOT}"
  "RUN_ROOT=${RUN_ROOT}"
  "CHECKPOINT=${CHECKPOINT}"
  "IMAGE=${IMAGE}"
  "OLD_TRAIN_ROOT=${OLD_TRAIN_ROOT}"
  "OLD_DEV_ROOT=${OLD_DEV_ROOT}"
  "QA_DEV_ROOT=${QA_DEV_ROOT}"
  "QA_HELDOUT_ROOT=${QA_HELDOUT_ROOT}"
  "NEW_TRAIN_ROOT=${NEW_TRAIN_ROOT}"
  "NEW_DEV_ROOT=${NEW_DEV_ROOT}"
  "RATIO_SPECS=${RATIO_SPECS}"
  "DATASETS=${DATASETS}"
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
  "MAX_DF_RATIO=${MAX_DF_RATIO}"
  "EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE}"
  "FULL_EVAL_DOC_BATCH_SIZE=${FULL_EVAL_DOC_BATCH_SIZE}"
  "FULL_EVAL_QUERY_BATCH_SIZE=${FULL_EVAL_QUERY_BATCH_SIZE}"
  "SEED=${SEED}"
  "RUN_TARGET_TEST_EVAL=${RUN_TARGET_TEST_EVAL}"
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
