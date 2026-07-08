#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s20a-atom-local20-qwen4-b2recall020-smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s20a_atom_local20_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s20-atom-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

MANIFEST="${MANIFEST:-${RUNS_ROOT}/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}"
TRAIN_LOCAL20_SCORE="${TRAIN_LOCAL20_SCORE:-${RUNS_ROOT}/rankstage-l-p15b-train-audit-v1/qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z/calibrated/depth20/qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z_train_top100_depth20_negative_log_rank_a0p5.scores.jsonl}"
VALIDATION_LOCAL20_SCORE="${VALIDATION_LOCAL20_SCORE:-${RUNS_ROOT}/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/calibrated/depth20/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z_validation_top100_depth20_negative_log_rank_a0p5.scores.jsonl}"
TEST_LOCAL20_SCORE="${TEST_LOCAL20_SCORE:-${RUNS_ROOT}/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/calibrated/depth20/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z_test_top100_depth20_negative_log_rank_a0p5.scores.jsonl}"

INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-v1/bm25sae_stageb_best.pt}"
CANDIDATE_K="${CANDIDATE_K:-20}"
N_FEATURES="${N_FEATURES:-16384}"
FEATURE_K="${FEATURE_K:-96}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-96}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
TRAIN_STEPS="${TRAIN_STEPS:-1000}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
EVAL_EVERY="${EVAL_EVERY:-100}"
LR="${LR:-5.0e-6}"
MISSING_SCORE_ACTION="${MISSING_SCORE_ACTION:-skip}"
SEED="${SEED:-42020}"
SAVE_STEPS="${SAVE_STEPS:-250,500,750,1000}"

TRAIN_ROOT="${TRAIN_ROOT:-${OUTPUT_ROOT}/candidate_roots/train_local20}"
EVAL_ROOT="${EVAL_ROOT:-${OUTPUT_ROOT}/candidate_roots/validation_local20}"
TEST_ROOT="${TEST_ROOT:-${OUTPUT_ROOT}/candidate_roots/test_local20}"
POSTHOC_EVAL_ROOT="${POSTHOC_EVAL_ROOT:-${OUTPUT_ROOT}/posthoc_candidate_eval}"
DATASETS="${DATASETS:-fever fiqa hotpotqa msmarco nfcorpus quora}"

EMBEDDING_ROOTS=(
  "${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_train_pplx_candidate_root_h160_clean"
  "${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_gate_dev_pplx_candidate_root_h160_clean"
  "${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_heldout_pplx_candidate_root_h160_clean"
  "${RUNS_ROOT}/m130-pplx-corpus"
)

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${MANIFEST}" \
  "${TRAIN_LOCAL20_SCORE}" \
  "${VALIDATION_LOCAL20_SCORE}" \
  "${TEST_LOCAL20_SCORE}" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/build_rankstage_l_atom_candidate_root.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \
  "${REPO_ROOT}/scripts/research_sae_m351_candidate_root_checkpoint_eval.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/bm25sae_stageb_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/bm25sae_stageb_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

EMBED_ARGS=()
for root in "${EMBEDDING_ROOTS[@]}"; do
  EMBED_ARGS+=(--embedding-root "$root")
done
DATASET_ARGS=()
for dataset in ${DATASETS}; do
  DATASET_ARGS+=(--dataset "$dataset")
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== RankStage-L2 S20a atom local20 smoke start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "test_root=${TEST_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "datasets=${DATASETS}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

mkdir -p "${OUTPUT_ROOT}"

build_root() {
  local split="\$1"
  local score_file="\$2"
  local root="\$3"
  echo "[build_root] split=\${split} root=\${root} score=\${score_file}"
  PYTHONPATH="${REPO_ROOT}/scripts" python3 "${REPO_ROOT}/scripts/build_rankstage_l_atom_candidate_root.py" \\
    --manifest "${MANIFEST}" \\
    --score-file "\${score_file}" \\
    ${EMBED_ARGS[*]@Q} \\
    ${DATASET_ARGS[*]@Q} \\
    --output-root "\${root}" \\
    --split "\${split}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --source-family "rankstage_l2_s20a_qwen4_local20" \\
    --row-weight-mode source \\
    --missing-score-action "${MISSING_SCORE_ACTION}" \\
    --missing-embedding-action skip
}

build_root train "${TRAIN_LOCAL20_SCORE}" "${TRAIN_ROOT}"
build_root validation "${VALIDATION_LOCAL20_SCORE}" "${EVAL_ROOT}"
build_root test "${TEST_LOCAL20_SCORE}" "${TEST_ROOT}"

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
    --output-dir "${OUTPUT_ROOT}"
    --candidate-k "${CANDIDATE_K}"
    --n-features "${N_FEATURES}"
    --feature-k "${FEATURE_K}"
    --query-feature-k "${QUERY_FEATURE_K}"
    --doc-feature-k "${DOC_FEATURE_K}"
    --retrieval-k 10
    --steps "${TRAIN_STEPS}"
    --st-after 1
    --batch-size "${TRAIN_BATCH_SIZE}"
    --eval-batch-size "${EVAL_BATCH_SIZE}"
    --lr "${LR}"
    --device cuda
    --amp-dtype bf16
    --matmul-precision high
    --optimizer-fused auto
    --torch-compile off
    --freeze-fusion-scales
    --initial-sae-scale 1.0
    --initial-bm25-scale 0.45
    --fusion-normalize-sae
    --fusion-bm25-mode additive
    --primary-loss-score semantic
    --sae-score-mode sparse_dot
    --loss-recall 0.20
    --loss-single-ce 0.0
    --loss-multi-ce 0.80
    --loss-teacher-kl 0.10
    --loss-teacher-rank-pairwise 0.05
    --loss-teacher-positive-ce 0.0
    --loss-row-pairwise-preference 0.0
    --loss-old-only-pairwise 0.0
    --loss-complement 0.0
    --loss-final-hard-pairwise 0.0
    --loss-sae-hard-pairwise 0.05
    --loss-final-graded-pairwise 0.0
    --loss-sae-graded-pairwise 0.0
    --loss-final-bm25-noharm 0.05
    --loss-sae-bm25-noharm 0.05
    --loss-reconstruction 0.0
    --loss-k-budget 0.0
    --loss-scale-regularization 0.0
    --loss-high-df-regularization 0.0
    --selection-hit-k 20
    --selection-hit-weight 1.3
    --selection-mrr-weight 0.8
    --selection-scale-drift-weight 0.0
    --eval-every "${EVAL_EVERY}"
    --save-checkpoint-steps "${SAVE_STEPS}"
    --no-initial-eval
    --seed "${SEED}"
    --indexed-doc-bank
    --checkpoint-prefix bm25sae_stageb
    --summary-filename bm25sae_stageb_summary.json
    --checkpoint-stage rankstage_l2_s20a_atom_local20_smoke
    --lineage "b2-recall020 atom checkpoint + RankStage Qwen4 local20 teacher scores"
    --experiment-stage RankStage-L2-S20a
    --stage-b-rows-label rankstage_l2_s20a_qwen4_local20
)

printf 'docker_train_command='
printf '%q ' "\${docker_cmd[@]}"
printf '\\n'
"\${docker_cmd[@]}"

if [[ -s "${OUTPUT_ROOT}/bm25sae_stageb_best.pt" ]]; then
  eval_container="${SESSION_NAME}_eval"
  eval_container="\${eval_container//[^A-Za-z0-9_]/_}"
  docker rm -f "\${eval_container}" >/dev/null 2>&1 || true
  docker run --rm \\
    --name "\${eval_container}" \\
    --gpus "device=0" \\
    --shm-size 8g \\
    --ipc=host \\
    -e CUDA_VISIBLE_DEVICES=0 \\
    -e NVIDIA_VISIBLE_DEVICES=0 \\
    -e PYTHONUNBUFFERED=1 \\
    -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \\
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
    -v "${REPO_ROOT}:${REPO_ROOT}" \\
    -w "${REPO_ROOT}" \\
    "${IMAGE}" \\
    python3 scripts/research_sae_m351_candidate_root_checkpoint_eval.py \\
      --candidate-root "${EVAL_ROOT}" \\
      --candidate-root "${TEST_ROOT}" \\
      --checkpoint "${INIT_CHECKPOINT}" \\
      --checkpoint "${OUTPUT_ROOT}/bm25sae_stageb_best.pt" \\
      --checkpoint-label init_b2_recall020 \\
      --checkpoint-label s20a_atom_local20_best \\
      --candidate-k "${CANDIDATE_K}" \\
      --batch-size "${EVAL_BATCH_SIZE}" \\
      --device cuda \\
      --output-root "${POSTHOC_EVAL_ROOT}" \\
      --overwrite
else
  echo "missing trained best checkpoint; skip posthoc eval" >&2
fi

echo "==== RankStage-L2 S20a atom local20 smoke done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
