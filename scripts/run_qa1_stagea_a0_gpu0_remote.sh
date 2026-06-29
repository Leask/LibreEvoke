#!/usr/bin/env bash
set -Eeuo pipefail

# Qa1-A0 Stage-A smoke on remote GPU0.
#
# This is the first from-zero reconstruction + AuxK run. It assumes Qa0 roots
# already exist and starts one detached tmux session. It does not kill existing
# sessions or containers with the same name.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_ROOT="${QA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1}"
TRAIN_ROOT="${TRAIN_ROOT:-${QA_ROOT}/data/qa_train_root_v1}"
EVAL_ROOT="${EVAL_ROOT:-${QA_ROOT}/data/qa_dev_proxy_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-qa1-stagea-a0-recon-auxk-b500-v1}"
SESSION="${SESSION:-${RUN_NAME//-/_}}"
CONTAINER="${CONTAINER:-${SESSION}_docker}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${QA_ROOT}/logs/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${QA_ROOT}/logs/${SESSION}.host.sh}"

N_FEATURES="${N_FEATURES:-16384}"
FEATURE_K="${FEATURE_K:-96}"
MAX_STEPS="${MAX_STEPS:-500}"
BATCH_SIZE="${BATCH_SIZE:-384}"
LR="${LR:-1.0e-4}"
EVAL_EVERY="${EVAL_EVERY:-100}"
SAVE_EVERY="${SAVE_EVERY:-250}"
QUERY_REPEAT="${QUERY_REPEAT:-2}"
WEIGHT_AUXK_DEAD_LATENT="${WEIGHT_AUXK_DEAD_LATENT:-0.03125}"
AUXK_DEAD_LATENT_K="${AUXK_DEAD_LATENT_K:-512}"
SEED="${SEED:-42051}"

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  DIFFSAE_ROOT="${DIFFSAE_ROOT}" \
  RUNS_ROOT="${RUNS_ROOT}" \
  QA_ROOT="${QA_ROOT}" \
  TRAIN_ROOT="${TRAIN_ROOT}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  LOG_ROOT="${LOG_ROOT}" \
  IMAGE="${IMAGE}" \
  RUN_NAME="${RUN_NAME}" \
  SESSION="${SESSION}" \
  CONTAINER="${CONTAINER}" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  N_FEATURES="${N_FEATURES}" \
  FEATURE_K="${FEATURE_K}" \
  MAX_STEPS="${MAX_STEPS}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  LR="${LR}" \
  EVAL_EVERY="${EVAL_EVERY}" \
  SAVE_EVERY="${SAVE_EVERY}" \
  QUERY_REPEAT="${QUERY_REPEAT}" \
  WEIGHT_AUXK_DEAD_LATENT="${WEIGHT_AUXK_DEAD_LATENT}" \
  AUXK_DEAD_LATENT_K="${AUXK_DEAD_LATENT_K}" \
  SEED="${SEED}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

mkdir -p "${QA_ROOT}/logs" "${LOG_ROOT}" "${RUNS_ROOT}"
if tmux has-session -t "${SESSION}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
  echo "docker container already exists: ${CONTAINER}" >&2
  exit 1
fi
for path in \
  "${QA_ROOT}/manifests/qa0_manifest_index_v1.json" \
  "${TRAIN_ROOT}/documents.jsonl" \
  "${TRAIN_ROOT}/queries.jsonl" \
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${EVAL_ROOT}/documents.jsonl" \
  "${EVAL_ROOT}/queries.jsonl" \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_a_pretrain.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done
QA0_MANIFEST="${QA_ROOT}/manifests/qa0_manifest_index_v1.json" python3 - <<'PY'
import json
import os
import sys

path = os.environ['QA0_MANIFEST']
payload = json.load(open(path, encoding='utf-8'))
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
if [[ -s "${OUTPUT_DIR}/bm25sae_stagea_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_DIR}/bm25sae_stagea_summary.json" >&2
  exit 1
fi

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Qa1-A0 Stage-A start $(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "steps=${MAX_STEPS} batch=${BATCH_SIZE} lr=${LR}"
echo "n_features=${N_FEATURES} feature_k=${FEATURE_K}"
echo "auxk_dead_weight=${WEIGHT_AUXK_DEAD_LATENT} auxk=${AUXK_DEAD_LATENT_K}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

docker run --rm \
  --name "${CONTAINER}" \
  --gpus "device=0" \
  --shm-size 8g \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
  -v "${REPO_ROOT}:${REPO_ROOT}" \
  -w "${REPO_ROOT}" \
  "${IMAGE}" \
  python3 scripts/research_sae_m130_bm25sae_stage_a_pretrain.py \
    --documents "${TRAIN_ROOT}/documents.jsonl" \
    --queries "${TRAIN_ROOT}/queries.jsonl" \
    --output-dir "${OUTPUT_DIR}" \
    --run-name "${RUN_NAME}" \
    --checkpoint-id "${RUN_NAME}" \
    --lineage "Qa1-A0 from-zero reconstruction plus AuxK dead-latent loss" \
    --experiment-stage "Qa1-A0" \
    --stage-a-objective "reconstruction + AuxK dead-latent health baseline" \
    --n-features "${N_FEATURES}" \
    --feature-k "${FEATURE_K}" \
    --batch-size "${BATCH_SIZE}" \
    --epochs 50 \
    --max-steps "${MAX_STEPS}" \
    --query-repeat "${QUERY_REPEAT}" \
    --lr "${LR}" \
    --weight-reconstruction 1.0 \
    --weight-cosine 0.0 \
    --weight-neighborhood-kl 0.0 \
    --weight-neighborhood-mse 0.0 \
    --weight-activation-l1 0.0 \
    --weight-fanout 0.0 \
    --weight-auxk-dead-latent "${WEIGHT_AUXK_DEAD_LATENT}" \
    --auxk-dead-latent-k "${AUXK_DEAD_LATENT_K}" \
    --candidate-eval-root "${EVAL_ROOT}" \
    --candidate-eval-k 160 \
    --candidate-eval-batch-size 64 \
    --max-candidate-eval-rows 512 \
    --eval-every "${EVAL_EVERY}" \
    --save-every "${SAVE_EVERY}" \
    --amp-dtype bf16 \
    --matmul-precision high \
    --optimizer-fused auto \
    --torch-compile off \
    --device cuda \
    --seed "${SEED}"

echo "==== Qa1-A0 Stage-A done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' \
DIFFSAE_ROOT='${DIFFSAE_ROOT}' RUNS_ROOT='${RUNS_ROOT}' \
QA_ROOT='${QA_ROOT}' TRAIN_ROOT='${TRAIN_ROOT}' EVAL_ROOT='${EVAL_ROOT}' \
IMAGE='${IMAGE}' RUN_NAME='${RUN_NAME}' SESSION='${SESSION}' \
CONTAINER='${CONTAINER}' OUTPUT_DIR='${OUTPUT_DIR}' LOG_PATH='${LOG_PATH}' \
N_FEATURES='${N_FEATURES}' FEATURE_K='${FEATURE_K}' \
MAX_STEPS='${MAX_STEPS}' BATCH_SIZE='${BATCH_SIZE}' LR='${LR}' \
EVAL_EVERY='${EVAL_EVERY}' SAVE_EVERY='${SAVE_EVERY}' \
QUERY_REPEAT='${QUERY_REPEAT}' \
WEIGHT_AUXK_DEAD_LATENT='${WEIGHT_AUXK_DEAD_LATENT}' \
AUXK_DEAD_LATENT_K='${AUXK_DEAD_LATENT_K}' SEED='${SEED}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
REMOTE
