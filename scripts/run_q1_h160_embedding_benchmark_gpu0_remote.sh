#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUN_ROOT="${RUN_ROOT:-${REMOTE_ROOT}/runs/ii42-rlt-sae-q1-data-mined-hard-v1}"
TEXT_ROOT="${TEXT_ROOT:-${RUN_ROOT}/text_candidate_roots_h160_clean}"
BENCH_ROOT="${BENCH_ROOT:-${RUN_ROOT}/embedding_benchmark_h160_regen_20260624}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-q1-pplx-embed:st}"
SESSION="${SESSION:-q1_h160_embedding_benchmark_gpu0_v1}"
CONTAINER="${CONTAINER:-${SESSION}_docker}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

DOC_SAMPLE_ROWS="${DOC_SAMPLE_ROWS:-1024}"
QUERY_SAMPLE_ROWS="${QUERY_SAMPLE_ROWS:-2048}"
MAX_SEQ_LENGTHS="${MAX_SEQ_LENGTHS:-256 384 512}"
MAX_TEXT_CHARS_LIST="${MAX_TEXT_CHARS_LIST:-3000 4500 6000}"
DOC_BATCHES="${DOC_BATCHES:-32 48 64 96 128}"
QUERY_BATCHES="${QUERY_BATCHES:-128 256 384 512 768}"
BUFFER_SIZES="${BUFFER_SIZES:-2048 4096 8192}"

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  RUN_ROOT="${RUN_ROOT}" \
  TEXT_ROOT="${TEXT_ROOT}" \
  BENCH_ROOT="${BENCH_ROOT}" \
  LOG_ROOT="${LOG_ROOT}" \
  IMAGE="${IMAGE}" \
  SESSION="${SESSION}" \
  CONTAINER="${CONTAINER}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  DOC_SAMPLE_ROWS="${DOC_SAMPLE_ROWS}" \
  QUERY_SAMPLE_ROWS="${QUERY_SAMPLE_ROWS}" \
  MAX_SEQ_LENGTHS="${MAX_SEQ_LENGTHS}" \
  MAX_TEXT_CHARS_LIST="${MAX_TEXT_CHARS_LIST}" \
  DOC_BATCHES="${DOC_BATCHES}" \
  QUERY_BATCHES="${QUERY_BATCHES}" \
  BUFFER_SIZES="${BUFFER_SIZES}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

mkdir -p "${BENCH_ROOT}" "${LOG_ROOT}"
if tmux has-session -t "${SESSION}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  exit 1
fi
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
  echo "docker container already exists: ${CONTAINER}" >&2
  exit 1
fi
for path in \
  "${TEXT_ROOT}/q1_train_text_candidate_root/documents.jsonl" \
  "${TEXT_ROOT}/q1_train_text_candidate_root/queries.jsonl" \
  "${REPO_ROOT}/scripts/research_sae_pplx_embed_benchmark_matrix.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done
if [[ -s "${BENCH_ROOT}/benchmark_summary.json" ]]; then
  echo "benchmark summary already exists: ${BENCH_ROOT}/benchmark_summary.json" >&2
  exit 1
fi

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q1 H160 embedding benchmark start $(date -Is) ===="
echo "bench_root=${BENCH_ROOT}"
echo "text_root=${TEXT_ROOT}"
echo "doc_sample_rows=${DOC_SAMPLE_ROWS}"
echo "query_sample_rows=${QUERY_SAMPLE_ROWS}"
echo "max_seq_lengths=${MAX_SEQ_LENGTHS}"
echo "max_text_chars_list=${MAX_TEXT_CHARS_LIST}"
echo "doc_batches=${DOC_BATCHES}"
echo "query_batches=${QUERY_BATCHES}"
echo "buffer_sizes=${BUFFER_SIZES}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

docker run --rm \
  --name "${CONTAINER}" \
  --gpus "device=0" \
  --shm-size 8g \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -e HF_HOME="${REMOTE_ROOT}/hf-cache" \
  -e HF_HUB_CACHE="${REMOTE_ROOT}/hf-cache/hub" \
  -e TRANSFORMERS_CACHE="${REMOTE_ROOT}/hf-cache/transformers" \
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
  -v "${REPO_ROOT}:${REPO_ROOT}" \
  -w "${REPO_ROOT}" \
  "${IMAGE}" \
  python3 scripts/research_sae_pplx_embed_benchmark_matrix.py \
    --documents "${TEXT_ROOT}/q1_train_text_candidate_root/documents.jsonl" \
    --queries "${TEXT_ROOT}/q1_train_text_candidate_root/queries.jsonl" \
    --output-dir "${BENCH_ROOT}" \
    --device cuda \
    --trust-remote-code \
    --doc-sample-rows "${DOC_SAMPLE_ROWS}" \
    --query-sample-rows "${QUERY_SAMPLE_ROWS}" \
    --max-seq-lengths "${MAX_SEQ_LENGTHS}" \
    --max-text-chars-list "${MAX_TEXT_CHARS_LIST}" \
    --doc-batches "${DOC_BATCHES}" \
    --query-batches "${QUERY_BATCHES}" \
    --buffer-sizes "${BUFFER_SIZES}"

echo "==== Q1 H160 embedding benchmark done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' RUN_ROOT='${RUN_ROOT}' \
TEXT_ROOT='${TEXT_ROOT}' BENCH_ROOT='${BENCH_ROOT}' IMAGE='${IMAGE}' \
SESSION='${SESSION}' CONTAINER='${CONTAINER}' DOC_SAMPLE_ROWS='${DOC_SAMPLE_ROWS}' \
QUERY_SAMPLE_ROWS='${QUERY_SAMPLE_ROWS}' MAX_SEQ_LENGTHS='${MAX_SEQ_LENGTHS}' \
MAX_TEXT_CHARS_LIST='${MAX_TEXT_CHARS_LIST}' DOC_BATCHES='${DOC_BATCHES}' \
QUERY_BATCHES='${QUERY_BATCHES}' BUFFER_SIZES='${BUFFER_SIZES}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "bench_root=${BENCH_ROOT}"
echo "host_script=${HOST_SCRIPT}"
REMOTE
