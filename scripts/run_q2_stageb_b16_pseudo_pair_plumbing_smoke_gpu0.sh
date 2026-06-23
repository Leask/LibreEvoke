#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B16 bounded row-pairwise plumbing smoke on GPU0.
#
# This root is only a pseudo pair plumbing root:
# - not a formal training set
# - not official qrel
# - not safe judged negative
# - dense_scores/bm25_scores are placeholder zero values
#
# BM25 fusion is disabled for this smoke by default.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

PSEUDO_PAIR_ROOT="${PSEUDO_PAIR_ROOT:-${RUNS_ROOT}/ii42-q2-stageb-b16-pseudo-pair-root-v1}"
TRAIN_ROOT="${TRAIN_ROOT:-${PSEUDO_PAIR_ROOT}}"
EVAL_ROOT="${EVAL_ROOT:-${PSEUDO_PAIR_ROOT}}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b16-pseudo-pair-plumbing-smoke-v1}"
RUN_LABEL="${RUN_LABEL:-Q2 Stage-B B16 pseudo pair row-pairwise plumbing smoke}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"

TRAIN_STEPS="${TRAIN_STEPS:-20}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-10}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-10,20}"
TRAIN_ST_AFTER="${TRAIN_ST_AFTER:-1}"
LR="${LR:-1.0e-6}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
CANDIDATE_K="${CANDIDATE_K:-2}"
SELECTION_HIT_K="${SELECTION_HIT_K:-20}"
N_FEATURES="${N_FEATURES:-16384}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-64}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
SEED="${SEED:-42013}"
TORCH_COMPILE="${TORCH_COMPILE:-off}"
TORCH_COMPILE_MODE="${TORCH_COMPILE_MODE:-reduce-overhead}"
SPARSE_WEIGHT="${SPARSE_WEIGHT:-1.0}"
BM25_WEIGHT="${BM25_WEIGHT:-0.0}"
SPARSE_DOT_IDF_MODE="${SPARSE_DOT_IDF_MODE:-none}"
SPARSE_DOT_IDF_GAMMA="${SPARSE_DOT_IDF_GAMMA:-0.0}"
FORCE="${FORCE:-0}"
CHECKPOINT_STAGE="${CHECKPOINT_STAGE:-stage_b_b16_pseudo_pair_plumbing_smoke}"
LINEAGE="${LINEAGE:-Q2 Stage-B B16 bounded row-pairwise plumbing smoke from B5 step1500; pseudo pair root only; BM25 disabled}"
EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Q2-StageB-B16}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q2-stageb-b16:pseudo-pair-plumbing-root-smoke:candidate-k2:b-m310:bm25-off}"

MANIFEST_PATH="${MANIFEST_PATH:-${TRAIN_ROOT}/manifest.json}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if [[ "${CANDIDATE_K}" != "2" ]]; then
  echo "CANDIDATE_K must be 2 for this plumbing smoke; got ${CANDIDATE_K}" >&2
  exit 1
fi

if [[ "${BM25_WEIGHT}" != "0" && "${BM25_WEIGHT}" != "0.0" && "${BM25_WEIGHT}" != "0.00" ]]; then
  echo "BM25_WEIGHT must remain 0.0 for this placeholder-zero smoke; got ${BM25_WEIGHT}" >&2
  exit 1
fi

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${INIT_CHECKPOINT}" \
  "${TRAIN_ROOT}/candidate_rows.jsonl" \
  "${TRAIN_ROOT}/documents.jsonl" \
  "${TRAIN_ROOT}/queries.jsonl" \
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${EVAL_ROOT}/documents.jsonl" \
  "${EVAL_ROOT}/queries.jsonl" \
  "${MANIFEST_PATH}" \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

python3 - "${MANIFEST_PATH}" <<'PY'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
manifest = json.loads(manifest_path.read_text())
policy = manifest.get("policy") or {}

errors = []
if manifest.get("candidate_k") != 2:
    errors.append(f"candidate_k must be 2; got {manifest.get('candidate_k')!r}")
if policy.get("required_candidate_k") not in (None, 2):
    errors.append(
        "policy.required_candidate_k must be 2 when present; "
        f"got {policy.get('required_candidate_k')!r}"
    )
if manifest.get("trainable_without_additional_gate") is not False:
    errors.append(
        "manifest trainable_without_additional_gate must be false; "
        f"got {manifest.get('trainable_without_additional_gate')!r}"
    )
if policy.get("trainable_without_additional_gate") is not False:
    errors.append(
        "policy trainable_without_additional_gate must be false; "
        f"got {policy.get('trainable_without_additional_gate')!r}"
    )
if policy.get("purpose") != "pairwise_plumbing_root_smoke":
    errors.append(
        "policy purpose must be pairwise_plumbing_root_smoke; "
        f"got {policy.get('purpose')!r}"
    )

if errors:
    for error in errors:
        print(f"manifest gate failed: {error}", file=sys.stderr)
    sys.exit(1)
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
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "manifest_path=${MANIFEST_PATH}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} eval_batch=${EVAL_BATCH_SIZE} lr=${LR}"
echo "eval_every=${TRAIN_EVAL_EVERY} save_steps=${TRAIN_SAVE_STEPS}"
echo "candidate_k=${CANDIDATE_K} selection_hit_k=${SELECTION_HIT_K}"
echo "qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K} n_features=${N_FEATURES}"
echo "profile=B-m310 sae_score_mode=m310_latent_plus_sparse_dot sparse_weight=${SPARSE_WEIGHT} bm25_weight=${BM25_WEIGHT}"
echo "bm25/dense scores are placeholder zero in this pseudo pair root; BM25 disabled for smoke"
echo "loss=row_pairwise_preference_only weight=1.0 margin=0.05"
echo "torch_compile=${TORCH_COMPILE} mode=${TORCH_COMPILE_MODE}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

mkdir -p "${OUTPUT_DIR}"
container="${SESSION_NAME}_train"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true

DOCKER_CMD=(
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
    --initial-sae-scale 1.0
    --initial-bm25-scale "${BM25_WEIGHT}"
    --fusion-bm25-mode additive
    --sae-score-mode m310_latent_plus_sparse_dot
    --m310-latent-score-weight 1.0
    --m310-sparse-dot-weight "${SPARSE_WEIGHT}"
    --sparse-dot-idf-mode "${SPARSE_DOT_IDF_MODE}"
    --sparse-dot-idf-gamma "${SPARSE_DOT_IDF_GAMMA}"
    --latent-bm25-tf-transform binary
    --latent-bm25-query-transform raw
    --latent-bm25-length-mode l0
    --latent-bm25-k1 1.2
    --latent-bm25-b 0.0
    --latent-bm25-idf-source ema
    --latent-bm25-idf-ema-decay 0.95
    --latent-bm25-idf-snapshot-every "${TRAIN_EVAL_EVERY}"
    --loss-recall 0.0
    --loss-single-ce 0.0
    --loss-multi-ce 0.0
    --loss-teacher-kl 0.0
    --loss-teacher-rank-pairwise 0.0
    --loss-teacher-positive-ce 0.0
    --loss-row-pairwise-preference 1.0
    --row-pairwise-margin 0.05
    --loss-old-only-pairwise 0.0
    --old-only-pairwise-margin 0.05
    --old-only-pairwise-multiplier 8.0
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
    --high-df-regularization-threshold 0.12
    --selection-hit-k "${SELECTION_HIT_K}"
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
printf '%q ' "\${DOCKER_CMD[@]}"
printf '\\n'
"\${DOCKER_CMD[@]}"

echo "==== ${RUN_LABEL} done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
