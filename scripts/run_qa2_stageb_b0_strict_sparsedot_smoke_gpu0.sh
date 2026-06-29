#!/usr/bin/env bash
set -Eeuo pipefail

# Qa2-B0 strict sparse-dot Stage-B smoke on GPU0.
#
# This is the first Qa2 executable slice after Qa1 posting/geometry gates.
# It trains from a persisted Qa1 saved-best checkpoint using semantic
# sparse_dot CE only. BM25/fusion scores may be logged for diagnostics but are
# not used for primary loss or best-checkpoint selection.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_ROOT="${QA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1}"
QA_MANIFEST="${QA_MANIFEST:-${QA_ROOT}/manifests/qa0_manifest_index_v2.json}"
TRAIN_ROOT="${TRAIN_ROOT:-${QA_ROOT}/data/qa_train_root_v2}"
EVAL_ROOT="${EVAL_ROOT:-${QA_ROOT}/data/qa_dev_proxy_v2}"
LOG_ROOT="${LOG_ROOT:-${QA_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-v1/bm25sae_stagea_best.pt}"

RUN_NAME="${RUN_NAME:-ii42-qa2-stageb-b0-strict-sparsedot-q128init-q96d192-lr1e6-b500-v1}"
RUN_LABEL="${RUN_LABEL:-Qa2-B0 strict sparse-dot smoke q128-init q96/d192}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
TRAIN_ST_AFTER="${TRAIN_ST_AFTER:-1}"
LR="${LR:-1.0e-6}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
CANDIDATE_K="${CANDIDATE_K:-160}"
MAX_TRAIN_ROWS="${MAX_TRAIN_ROWS:-0}"
MAX_EVAL_ROWS="${MAX_EVAL_ROWS:-0}"
N_FEATURES="${N_FEATURES:-16384}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-96}"
DOC_FEATURE_K="${DOC_FEATURE_K:-192}"
SEED="${SEED:-42081}"
TORCH_COMPILE="${TORCH_COMPILE:-off}"
TORCH_COMPILE_MODE="${TORCH_COMPILE_MODE:-reduce-overhead}"

INITIAL_SAE_SCALE="${INITIAL_SAE_SCALE:-1.0}"
INITIAL_BM25_SCALE="${INITIAL_BM25_SCALE:-0.000001}"
SPARSE_DOT_IDF_MODE="${SPARSE_DOT_IDF_MODE:-none}"
SPARSE_DOT_IDF_GAMMA="${SPARSE_DOT_IDF_GAMMA:-0.0}"
FORCE="${FORCE:-0}"

CHECKPOINT_STAGE="${CHECKPOINT_STAGE:-qa2_stageb_b0_strict_sparsedot_smoke}"
LINEAGE="${LINEAGE:-Qa2-B0 strict sparse-dot smoke from Qa1 q128 saved-best; q96/d192 semantic CE only}"
EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa2-B0}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-qa2-b0:qa_train_root_v2:q128init:q96d192:sparsedot-semantic}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}" "${OUTPUT_DIR}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${QA_MANIFEST}" \
  "${INIT_CHECKPOINT}" \
  "${TRAIN_ROOT}/candidate_rows.jsonl" \
  "${TRAIN_ROOT}/documents.jsonl" \
  "${TRAIN_ROOT}/queries.jsonl" \
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${EVAL_ROOT}/documents.jsonl" \
  "${EVAL_ROOT}/queries.jsonl" \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

QA0_MANIFEST="${QA_MANIFEST}" python3 - <<'PY'
import json
import os
import sys

payload = json.load(open(os.environ['QA0_MANIFEST'], encoding='utf-8'))
leakage = payload.get('leakage') or {}
required_zero = (
    'train_dev_query_overlap_count',
    'train_heldout_query_overlap_count',
    'train_final_test_overlap_count',
    'diagnostic_only_count_in_train_root',
)
bad = {
    key: leakage.get(key)
    for key in required_zero
    if int(leakage.get(key, -1)) != 0
}
if bad or leakage.get('pair_loss_default_enabled') not in (False, 0):
    print(f'Qa0 leakage gate failed: {leakage}', file=sys.stderr)
    raise SystemExit(1)
print(f'Qa0 leakage gate passed: {leakage}', flush=True)
PY

if [[ "${FORCE}" != "1" && -s "${OUTPUT_DIR}/bm25sae_stageb_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_DIR}/bm25sae_stageb_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== ${RUN_LABEL} start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"
echo "qa_manifest=${QA_MANIFEST}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "candidate_k=${CANDIDATE_K} max_train_rows=${MAX_TRAIN_ROWS} max_eval_rows=${MAX_EVAL_ROWS}"
echo "qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "loss=semantic sparse_dot multi-CE only"
echo "primary_loss_score=semantic selection_score=semantic sae_score_mode=sparse_dot"
echo "save_steps=${TRAIN_SAVE_STEPS}"
echo "torch_compile=${TORCH_COMPILE} mode=${TORCH_COMPILE_MODE}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

mkdir -p "${OUTPUT_DIR}"
container="${SESSION_NAME}_train"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true

docker_cmd=(
  docker run --rm
  --name "\${container}"
  --gpus "device=0"
  --shm-size 8g
  --ipc=host
  --ulimit memlock=-1
  --ulimit stack=67108864
  -e CUDA_VISIBLE_DEVICES=0
  -e NVIDIA_VISIBLE_DEVICES=0
  -e PYTHONUNBUFFERED=1
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src"
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
  -v "${REPO_ROOT}:${REPO_ROOT}"
  -w "${REPO_ROOT}"
  "${IMAGE}"
  python3 scripts/research_sae_m130_bm25sae_stage_b_train.py
    --train-root "${TRAIN_ROOT}"
    --eval-root "${EVAL_ROOT}"
    --init-checkpoint "${INIT_CHECKPOINT}"
    --run-name "${RUN_NAME}"
    --checkpoint-id "${RUN_NAME}"
    --output-dir "${OUTPUT_DIR}"
    --candidate-k "${CANDIDATE_K}"
    --max-train-rows "${MAX_TRAIN_ROWS}"
    --max-eval-rows "${MAX_EVAL_ROWS}"
    --n-features "${N_FEATURES}"
    --feature-k "${DOC_FEATURE_K}"
    --query-feature-k "${QUERY_FEATURE_K}"
    --doc-feature-k "${DOC_FEATURE_K}"
    --active-k-schedule none
    --steps "${TRAIN_STEPS}"
    --st-after "${TRAIN_ST_AFTER}"
    --batch-size "${TRAIN_BATCH_SIZE}"
    --eval-batch-size "${EVAL_BATCH_SIZE}"
    --lr "${LR}"
    --device cuda
    --amp-dtype bf16
    --matmul-precision high
    --optimizer-fused auto
    --torch-compile "${TORCH_COMPILE}"
    --torch-compile-mode "${TORCH_COMPILE_MODE}"
    --freeze-fusion-scales
    --initial-sae-scale "${INITIAL_SAE_SCALE}"
    --initial-bm25-scale "${INITIAL_BM25_SCALE}"
    --fusion-bm25-mode additive
    --primary-loss-score semantic
    --selection-score semantic
    --sae-score-mode sparse_dot
    --sparse-dot-idf-mode "${SPARSE_DOT_IDF_MODE}"
    --sparse-dot-idf-gamma "${SPARSE_DOT_IDF_GAMMA}"
    --latent-bm25-idf-source auto
    --loss-recall 0.0
    --loss-single-ce 0.0
    --loss-multi-ce 1.0
    --loss-teacher-kl 0.0
    --loss-teacher-rank-pairwise 0.0
    --loss-teacher-positive-ce 0.0
    --loss-row-pairwise-preference 0.0
    --loss-old-only-pairwise 0.0
    --loss-complement 0.0
    --loss-final-hard-pairwise 0.0
    --loss-sae-hard-pairwise 0.0
    --loss-final-graded-pairwise 0.0
    --loss-sae-graded-pairwise 0.0
    --loss-final-bm25-noharm 0.0
    --loss-sae-bm25-noharm 0.0
    --loss-reconstruction 0.0
    --loss-k-budget 0.0
    --loss-scale-regularization 0.0
    --loss-high-df-regularization 0.0
    --selection-hit-k 20
    --selection-hit-weight 1.0
    --selection-mrr-weight 1.0
    --selection-scale-drift-weight 0.0
    --eval-every "${TRAIN_EVAL_EVERY}"
    --save-checkpoint-steps "${TRAIN_SAVE_STEPS}"
    --no-initial-eval
    --seed "${SEED}"
    --indexed-doc-bank
    --checkpoint-prefix bm25sae_stageb
    --summary-filename bm25sae_stageb_summary.json
    --checkpoint-stage "${CHECKPOINT_STAGE}"
    --lineage "${LINEAGE}"
    --experiment-stage "${EXPERIMENT_STAGE}"
    --stage-b-rows-label "${STAGE_B_ROWS_LABEL}"
)

printf 'docker_command='
printf '%q ' "\${docker_cmd[@]}"
printf '\\n'
"\${docker_cmd[@]}"

echo "==== ${RUN_LABEL} done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
