#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
DATA_ROOT="${DATA_ROOT:-${REMOTE_ROOT}/data}"
BEIR_ROOT="${BEIR_ROOT:-${DATA_ROOT}/beir_official}"
IMAGE="${IMAGE:-q1-pplx-embed:st}"
DOCKER_USER="${DOCKER_USER:-$(id -u):$(id -g)}"
HF_HOME_DIR="${HF_HOME_DIR:-${REMOTE_ROOT}/hf-cache}"

DATASET="${DATASET:?DATASET is required}"
MAX_QUERIES="${MAX_QUERIES:-20000}"
MAX_BACKGROUND_DOCS="${MAX_BACKGROUND_DOCS:-150000}"
MAX_TEXT_CHARS="${MAX_TEXT_CHARS:-6000}"
MIN_TEXT_CHARS="${MIN_TEXT_CHARS:-1}"
SPLITS="${SPLITS:-train,dev}"
MODEL_ID="${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-16}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE:-0}"
PPLX_MAX_SEQ_LENGTH="${PPLX_MAX_SEQ_LENGTH:-512}"
PPLX_MAX_TEXT_CHARS="${PPLX_MAX_TEXT_CHARS:-6000}"
PROGRESS_EVERY="${PROGRESS_EVERY:-1000}"
FORCE="${FORCE:-0}"

SAFE_DATASET="${DATASET//[^A-Za-z0-9_]/_}"
RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s30a-beir-train-subset-${SAFE_DATASET}-q${MAX_QUERIES}-bg${MAX_BACKGROUND_DOCS}_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s30a_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s30-beir-train-subset-v1/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/.materialized_done" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${BEIR_ROOT}/${DATASET}/corpus.jsonl" \
  "${BEIR_ROOT}/${DATASET}/queries.jsonl" \
  "${REPO_ROOT}/scripts/build_rankstage_l2_beir_train_subset_root.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_st_embed_jsonl.py"
do
  if [[ ! -e "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail
mkdir -p "${OUTPUT_ROOT}"
echo "==== RankStage-L2 S30a BEIR train subset materialize start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "dataset=${DATASET}"
echo "beir_root=${BEIR_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "splits=${SPLITS} max_queries=${MAX_QUERIES} max_background_docs=${MAX_BACKGROUND_DOCS}"
echo "model_id=${MODEL_ID}"
echo "hf_home=${HF_HOME_DIR}"
echo "doc_batch_size=${DOC_BATCH_SIZE} query_batch_size=${QUERY_BATCH_SIZE}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

if [[ "${FORCE}" == "1" ]]; then
  rm -f "${OUTPUT_ROOT}/.materialized_done"
fi

python3 "${REPO_ROOT}/scripts/build_rankstage_l2_beir_train_subset_root.py" \\
  --beir-root "${BEIR_ROOT}" \\
  --dataset "${DATASET}" \\
  --output-root "${OUTPUT_ROOT}" \\
  --splits "${SPLITS}" \\
  --max-queries "${MAX_QUERIES}" \\
  --max-background-docs "${MAX_BACKGROUND_DOCS}" \\
  --max-text-chars "${MAX_TEXT_CHARS}" \\
  --min-text-chars "${MIN_TEXT_CHARS}"

container="${SESSION_NAME}_embed"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${container}" \\
  --gpus "device=0" \\
  --ipc=host \\
  --shm-size 8g \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=0 \\
  -e PYTHONUNBUFFERED=1 \\
  -e TOKENIZERS_PARALLELISM=false \\
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
  -e HF_HOME="${HF_HOME_DIR}" \\
  -e HF_HUB_CACHE="${HF_HOME_DIR}/hub" \\
  -e TRANSFORMERS_CACHE="${HF_HOME_DIR}/transformers" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -v /data/public/models:/data/public/models \\
  -w "${REPO_ROOT}" \\
  "${IMAGE}" \\
  bash -lc "
set -Eeuo pipefail
python3 scripts/research_sae_m130_st_embed_jsonl.py \\
  --input '${OUTPUT_ROOT}/documents.input.jsonl' \\
  --output '${OUTPUT_ROOT}/documents.jsonl' \\
  --model-id '${MODEL_ID}' \\
  --batch-size '${DOC_BATCH_SIZE}' \\
  --encode-buffer-size '${ENCODE_BUFFER_SIZE}' \\
  --device cuda \\
  --trust-remote-code \\
  --max-seq-length '${PPLX_MAX_SEQ_LENGTH}' \\
  --max-text-chars '${PPLX_MAX_TEXT_CHARS}' \\
  --resume \\
  --progress-every '${PROGRESS_EVERY}'
python3 scripts/research_sae_m130_st_embed_jsonl.py \\
  --input '${OUTPUT_ROOT}/queries.input.jsonl' \\
  --output '${OUTPUT_ROOT}/queries.jsonl' \\
  --model-id '${MODEL_ID}' \\
  --batch-size '${QUERY_BATCH_SIZE}' \\
  --encode-buffer-size '${ENCODE_BUFFER_SIZE}' \\
  --device cuda \\
  --trust-remote-code \\
  --max-seq-length '${PPLX_MAX_SEQ_LENGTH}' \\
  --max-text-chars '${PPLX_MAX_TEXT_CHARS}' \\
  --resume \\
  --progress-every '${PROGRESS_EVERY}'
chown -R '${DOCKER_USER}' '${OUTPUT_ROOT}'
"

date -Is >"${OUTPUT_ROOT}/.materialized_done"
echo "==== RankStage-L2 S30a BEIR train subset materialize done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
