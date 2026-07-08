#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-q1-pplx-embed:st}"
DOCKER_USER="${DOCKER_USER:-$(id -u):$(id -g)}"

DATASET="${DATASET:-scidocs}"
S27A_RUN_NAME="${S27A_RUN_NAME:?set S27A_RUN_NAME from the S27a SAE synthetic candidate run}"
S27A_ROOT="${S27A_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-data-v1/${S27A_RUN_NAME}}"
SOURCE_CANDIDATE_ROOT="${SOURCE_CANDIDATE_ROOT:-${S27A_ROOT}/candidate_roots/${DATASET}_m6e_sae_top20}"
SOURCE_MANIFEST="${SOURCE_MANIFEST:-${S27A_ROOT}/manifest/rankstage_l2_s27a_sae_synthetic_manifest.json}"
M150_BEIR_ROOT="${M150_BEIR_ROOT:-${RUNS_ROOT}/m150-beir-full-pplx}"
EMBEDDING_ROOT="${EMBEDDING_ROOT:-${M150_BEIR_ROOT}/${DATASET}}"

MODEL_ID="${MODEL_ID:-Qwen3-Reranker-4B-fixedtok-s27b}"
MODEL_PATH="${MODEL_PATH:-/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5}"
RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s27b-sae-synthetic-qwen-${DATASET}-preflight_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s27b_sae_synthetic_qwen_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-qwen-v1/${RUN_NAME}}"
SCORE_ROOT="${SCORE_ROOT:-${OUTPUT_ROOT}/score}"
ATOM_ROOT="${ATOM_ROOT:-${OUTPUT_ROOT}/candidate_roots/${DATASET}_m6e_sae_top20_qwen_pseudo}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

SPLIT="${SPLIT:-train}"
TOP_K="${TOP_K:-20}"
MAX_QUERIES_PER_SURFACE="${MAX_QUERIES_PER_SURFACE:-128}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_LENGTH="${MAX_LENGTH:-512}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
PAD_TO_MULTIPLE_OF="${PAD_TO_MULTIPLE_OF:-8}"
TEACHER_PSEUDO_POSITIVE_K="${TEACHER_PSEUDO_POSITIVE_K:-1}"

SUBSET_LABEL="qall"
if [[ "${MAX_QUERIES_PER_SURFACE}" -gt 0 ]]; then
  SUBSET_LABEL="q${MAX_QUERIES_PER_SURFACE}"
fi
SCORE_LABEL="${MODEL_ID}_top${TOP_K}_${SPLIT}_${SUBSET_LABEL}_smoke"
SCORE_LABEL="${SCORE_LABEL//\//_}"
SCORE_FILE="${SCORE_ROOT}/${SCORE_LABEL}.scores.jsonl"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${ATOM_ROOT}/candidate_rows.jsonl" ]]; then
  echo "completed output exists: ${ATOM_ROOT}" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${SOURCE_CANDIDATE_ROOT}/candidate_rows.jsonl" \
  "${SOURCE_MANIFEST}" \
  "${EMBEDDING_ROOT}/documents.jsonl" \
  "${EMBEDDING_ROOT}/queries.jsonl" \
  "${MODEL_PATH}" \
  "${REPO_ROOT}/scripts/score_rankstage_l_teacher.py" \
  "${REPO_ROOT}/scripts/build_rankstage_l_atom_candidate_root.py"
do
  if [[ ! -e "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail
mkdir -p "${OUTPUT_ROOT}" "${SCORE_ROOT}"
echo "==== RankStage-L2 S27b SAE synthetic Qwen preflight start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "source_manifest=${SOURCE_MANIFEST}"
echo "source_candidate_root=${SOURCE_CANDIDATE_ROOT}"
echo "score_file=${SCORE_FILE}"
echo "atom_root=${ATOM_ROOT}"
echo "embedding_root=${EMBEDDING_ROOT}"
echo "model_id=${MODEL_ID}"
echo "model_path=${MODEL_PATH}"
echo "split=${SPLIT} top_k=${TOP_K} max_queries_per_surface=${MAX_QUERIES_PER_SURFACE}"
echo "teacher_pseudo_positive_k=${TEACHER_PSEUDO_POSITIVE_K}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

container="${SESSION_NAME}_qwen"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${container}" \\
  --gpus "device=0" \\
  --ipc=host \\
  --shm-size 8g \\
  --user "${DOCKER_USER}" \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=0 \\
  -e PYTHONUNBUFFERED=1 \\
  -e PYTHONPATH="${REPO_ROOT}/scripts" \\
  -e HF_HOME=/data/public/models/huggingface \\
  -e HF_HUB_CACHE=/data/public/models/huggingface/hub \\
  -e TRANSFORMERS_OFFLINE=1 \\
  -e HF_DATASETS_OFFLINE=1 \\
  -e TOKENIZERS_PARALLELISM=false \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -v /data/public/models:/data/public/models \\
  -v /data/public/models/huggingface:/data/public/models/huggingface \\
  -w "${REPO_ROOT}" \\
  "${IMAGE}" \\
  bash -lc "
set -Eeuo pipefail
python3 scripts/score_rankstage_l_teacher.py \\
  --manifest '${SOURCE_MANIFEST}' \\
  --output-root '${SCORE_ROOT}' \\
  --model-id '${MODEL_ID}' \\
  --model-path '${MODEL_PATH}' \\
  --split '${SPLIT}' \\
  --top-k '${TOP_K}' \\
  --max-queries-per-surface '${MAX_QUERIES_PER_SURFACE}' \\
  --batch-size '${BATCH_SIZE}' \\
  --max-length '${MAX_LENGTH}' \\
  --backend causal_yes_no \\
  --device cuda \\
  --torch-dtype '${TORCH_DTYPE}' \\
  --attn-implementation '${ATTN_IMPLEMENTATION}' \\
  --pad-to-multiple-of '${PAD_TO_MULTIPLE_OF}' \\
  --m150-root '${M150_BEIR_ROOT}' \\
  --resume \\
  --flush-every 1
python3 scripts/build_rankstage_l_atom_candidate_root.py \\
  --manifest '${SOURCE_MANIFEST}' \\
  --score-file '${SCORE_FILE}' \\
  --embedding-root '${EMBEDDING_ROOT}' \\
  --output-root '${ATOM_ROOT}' \\
  --split '${SPLIT}' \\
  --candidate-k '${TOP_K}' \\
  --source-family 'rankstage_l2_s27b_m6e_sae_qwen_teacher_pseudo_${DATASET}' \\
  --row-weight-mode source \\
  --teacher-pseudo-labels when_no_positive \\
  --teacher-pseudo-positive-k '${TEACHER_PSEUDO_POSITIVE_K}' \\
  --missing-score-action fail \\
  --missing-embedding-action fail
"

echo "==== RankStage-L2 S27b SAE synthetic Qwen preflight done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "score_file=${SCORE_FILE}"
echo "atom_root=${ATOM_ROOT}"
