#!/usr/bin/env bash
set -Eeuo pipefail

# Mechanism smoke for missing-family data:
# split BEIR test-qrels queries into internal train/dev/test, train on train,
# select by dev candidate surface, and evaluate the trained checkpoint on the
# internal test split. This is intentionally not an official BEIR test result.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SOURCE_ROOT="${SOURCE_ROOT:-${RUNS_ROOT}/ii42-qa-missing-family-eval-smoke-simple-c6-v1/all-test}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-qa-missing-family-mechanism-smoke-v1}"
CHECKPOINT="${CHECKPOINT:-${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

DATASETS="${DATASETS:-trec-covid scidocs cqadupstack}"
SESSION="${SESSION:-ii42_qa_missing_family_mechanism_smoke_gpu0_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-100}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-100,250,500}"
LR="${LR:-2.0e-6}"
CANDIDATE_K="${CANDIDATE_K:-100}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-96}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE:-2048}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE:-64}"
SEED="${SEED:-42625}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${RUN_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${RUN_ROOT}/summary.json'"; then
    echo "completed output exists: ${RUN_ROOT}/summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_missing_family_mechanism_split.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${CHECKPOINT}"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

HOST_SCRIPT_CONTENT=$(cat <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA missing-family mechanism smoke start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "source_root=${SOURCE_ROOT}"
echo "run_root=${RUN_ROOT}"
echo "checkpoint=${CHECKPOINT}"
echo "datasets=${DATASETS}"
echo "steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "candidate_k=${CANDIDATE_K} qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "warning=BEIR test qrels are internally split for mechanism smoke only"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${RUN_ROOT}"
cat >"${RUN_ROOT}/MECHANISM_SMOKE_DO_NOT_DELETE.md" <<'EOF'
# Mechanism Smoke

This run intentionally splits BEIR test qrels into internal train/dev/test
subsets to test whether missing-family qrels can move the model. Do not cite
this as official BEIR test generalization, and do not delete it while the Qa
missing-family analysis is active.
EOF

python3 "${REPO_ROOT}/scripts/research_sae_qa_missing_family_mechanism_split.py" \
  --source-root "${SOURCE_ROOT}" \
  --output-root "${RUN_ROOT}/data" \
  --datasets ${DATASETS} \
  --seed "${SEED}" \
  --candidate-k "${CANDIDATE_K}" \
  --source-top-k 100 \
  --teacher-bm25-sae-rank-weight 1.0 \
  --teacher-sae-rank-weight 0.25 \
  --keep-hard-negative-order

train_root="${RUN_ROOT}/data/candidate_roots/train"
dev_root="${RUN_ROOT}/data/candidate_roots/dev"
train_output="${RUN_ROOT}/train_simple_c6_continuation"
train_container="${SESSION}_train"
train_container="${train_container//[^A-Za-z0-9_]/_}"
docker rm -f "${train_container}" >/dev/null 2>&1 || true

docker run --rm \
  --name "${train_container}" \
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
  -w "${REPO_ROOT}" \
  "${IMAGE}" \
  python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --train-root "${train_root}" \
    --eval-root "${dev_root}" \
    --init-checkpoint "${CHECKPOINT}" \
    --run-name "ii42-qa-missing-family-mechanism-smoke-v1" \
    --checkpoint-id "ii42-qa-missing-family-mechanism-smoke-v1" \
    --output-dir "${train_output}" \
    --candidate-k "${CANDIDATE_K}" \
    --n-features 16384 \
    --feature-k "${DOC_FEATURE_K}" \
    --query-feature-k "${QUERY_FEATURE_K}" \
    --doc-feature-k "${DOC_FEATURE_K}" \
    --steps "${TRAIN_STEPS}" \
    --st-after 1 \
    --batch-size "${TRAIN_BATCH_SIZE}" \
    --eval-batch-size 64 \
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
    --checkpoint-stage qa_missing_family_mechanism_smoke \
    --lineage "simple_c6 continuation on BEIR test-qrels internal train split; mechanism smoke only" \
    --experiment-stage "Qa-missing-family-mechanism-smoke" \
    --stage-b-rows-label "testqrels-internal-train-split"

best_checkpoint="${train_output}/bm25sae_stageb_best.pt"
if [[ ! -s "${best_checkpoint}" ]]; then
  echo "missing trained checkpoint: ${best_checkpoint}" >&2
  exit 1
fi

for dataset in ${DATASETS}; do
  corpus_root="${RUN_ROOT}/data/full_corpus_splits/${dataset}/test"
  source_dataset_root="${SOURCE_ROOT}/${dataset}"
  output_dir="${RUN_ROOT}/eval_trained_best/${dataset}"
  eval_container="${SESSION}_eval_${dataset}"
  eval_container="${eval_container//[^A-Za-z0-9_]/_}"
  docker rm -f "${eval_container}" >/dev/null 2>&1 || true

  docker run --rm \
    --name "${eval_container}" \
    --gpus "device=0" \
    --shm-size 8g \
    --ipc=host \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "${REPO_ROOT}:/workspace" \
    -v "${DIFFSAE_DIR}:/diffsae-codex" \
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
    -w /workspace \
    "${IMAGE}" \
    bash -lc "
set -Eeuo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
read SAE_WEIGHT BM25_WEIGHT < <(
  python3 scripts/research_sae_checkpoint_scales.py '${best_checkpoint}'
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
  --corpus-root '${corpus_root}' \
  --checkpoint '${best_checkpoint}' \
  --output-dir '${output_dir}' \
  --write-rankings \
  --bm25-cache '${source_dataset_root}/bm25_index_cache.pkl' \
  --score-fusion-sae-weight \"\$SAE_WEIGHT\" \
  --score-fusion-bm25-weight \"\$BM25_WEIGHT\" \
  --doc-active-k '${DOC_FEATURE_K}' \
  --query-active-k '${QUERY_FEATURE_K}' \
  --max-df-ratio '${MAX_DF_RATIO}' \
  --query-batch-size '${EVAL_QUERY_BATCH_SIZE}' \
  --doc-batch-size '${EVAL_DOC_BATCH_SIZE}' \
  --device cuda
"
done

python3 - <<'PY'
import json
import os
from pathlib import Path

run_root = Path(os.environ['RUN_ROOT'])
datasets = os.environ['DATASETS'].split()
baseline = json.loads((run_root / 'data' / 'baseline_split_metrics.json').read_text())
trained = {}
for dataset in datasets:
    path = run_root / 'eval_trained_best' / dataset / 'm110_full_corpus_index_eval.json'
    trained[dataset] = json.loads(path.read_text())['metrics']

summary = {
    'baseline_test_metrics': {
        'all': baseline['all']['test'],
        **{dataset: baseline[dataset]['test'] for dataset in datasets},
    },
    'checkpoint': str(run_root / 'train_simple_c6_continuation' / 'bm25sae_stageb_best.pt'),
    'datasets': datasets,
    'run_root': str(run_root),
    'trained_test_metrics': trained,
    'warning': 'Mechanism smoke only: BEIR test qrels were internally split.',
}
(run_root / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
PY

echo "==== QA missing-family mechanism smoke done $(date -Is) ===="
SCRIPT
)

printf '%s\n' "${HOST_SCRIPT_CONTENT}" | ssh "${REMOTE_HOST}" "cat > '${HOST_SCRIPT}' && chmod +x '${HOST_SCRIPT}'"

REMOTE_ENV=(
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "DIFFSAE_DIR=${DIFFSAE_DIR}"
  "SOURCE_ROOT=${SOURCE_ROOT}"
  "RUN_ROOT=${RUN_ROOT}"
  "CHECKPOINT=${CHECKPOINT}"
  "IMAGE=${IMAGE}"
  "DATASETS=${DATASETS}"
  "SESSION=${SESSION}"
  "TRAIN_STEPS=${TRAIN_STEPS}"
  "TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}"
  "TRAIN_EVAL_EVERY=${TRAIN_EVAL_EVERY}"
  "TRAIN_SAVE_STEPS=${TRAIN_SAVE_STEPS}"
  "LR=${LR}"
  "CANDIDATE_K=${CANDIDATE_K}"
  "QUERY_FEATURE_K=${QUERY_FEATURE_K}"
  "DOC_FEATURE_K=${DOC_FEATURE_K}"
  "MAX_DF_RATIO=${MAX_DF_RATIO}"
  "EVAL_DOC_BATCH_SIZE=${EVAL_DOC_BATCH_SIZE}"
  "EVAL_QUERY_BATCH_SIZE=${EVAL_QUERY_BATCH_SIZE}"
  "SEED=${SEED}"
)

printf -v remote_env_string '%q ' "${REMOTE_ENV[@]}"
ssh "${REMOTE_HOST}" "tmux new-session -d -s '${SESSION}' \"env ${remote_env_string} bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'\""

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "run_root=${RUN_ROOT}"
echo "host_script=${HOST_SCRIPT}"
