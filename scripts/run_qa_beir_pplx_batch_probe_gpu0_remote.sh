#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
IMAGE="${IMAGE:-q1-pplx-embed:st}"
INPUT="${INPUT:-${REMOTE_ROOT}/runs/m150-beir-full-pplx/climate-fever/documents.input.jsonl}"
BENCH_ROOT="${BENCH_ROOT:-${REMOTE_ROOT}/runs/m150-beir-full-pplx/_batch_probe_20260624}"
SESSION="${SESSION:-ii42_qa_beir_pplx_batch_probe_gpu0_v1}"
LOG_PATH="${LOG_PATH:-${REMOTE_ROOT}/logs/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${REMOTE_ROOT}/logs/${SESSION}.host.sh}"
SAMPLE_ROWS="${SAMPLE_ROWS:-32768}"
PPLX_MODEL_ID="${PPLX_MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
PPLX_MAX_SEQ_LENGTH="${PPLX_MAX_SEQ_LENGTH:-384}"
PPLX_MAX_TEXT_CHARS="${PPLX_MAX_TEXT_CHARS:-4000}"
CASES="${CASES:-32:1024 64:2048 128:4096 256:8192 384:8192}"

remote_cmd=(
  env
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "IMAGE=${IMAGE}"
  "INPUT=${INPUT}"
  "BENCH_ROOT=${BENCH_ROOT}"
  "SESSION=${SESSION}"
  "LOG_PATH=${LOG_PATH}"
  "HOST_SCRIPT=${HOST_SCRIPT}"
  "SAMPLE_ROWS=${SAMPLE_ROWS}"
  "PPLX_MODEL_ID=${PPLX_MODEL_ID}"
  "PPLX_MAX_SEQ_LENGTH=${PPLX_MAX_SEQ_LENGTH}"
  "PPLX_MAX_TEXT_CHARS=${PPLX_MAX_TEXT_CHARS}"
  "CASES=${CASES}"
  bash -s
)
printf -v remote_command '%q ' "${remote_cmd[@]}"

ssh "${REMOTE_HOST}" "${remote_command}" <<'REMOTE'
set -Eeuo pipefail

mkdir -p "$(dirname "${LOG_PATH}")" "${BENCH_ROOT}"
if tmux has-session -t "${SESSION}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi
if [[ ! -s "${INPUT}" ]]; then
  echo "missing benchmark input: ${INPUT}" >&2
  exit 1
fi

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

cd "${REPO_ROOT}"
mkdir -p "${BENCH_ROOT}"
BENCH_INPUT="${BENCH_ROOT}/climate_fever_${SAMPLE_ROWS}.jsonl"
SUMMARY="${BENCH_ROOT}/summary.log"

if [[ ! -s "${BENCH_INPUT}" ]]; then
  head -n "${SAMPLE_ROWS}" "${INPUT}" >"${BENCH_INPUT}"
fi

cat >"${BENCH_ROOT}/README_DO_NOT_DELETE_WHILE_RUNNING.md" <<EOF
# Temporary GPU0 batch probe

This directory contains temporary benchmark outputs for selecting PPLX embedding
batch/buffer settings before resuming II-42 QA data materialization. It can be
removed only after benchmark results are recorded and no process is using it.
EOF

echo "==== PPLX batch probe start $(date -Is) ====" | tee -a "${SUMMARY}"
echo "input=${BENCH_INPUT}" | tee -a "${SUMMARY}"
echo "cases=${CASES}" | tee -a "${SUMMARY}"
echo "gpu_policy=GPU0 only" | tee -a "${SUMMARY}"

run_case() {
  local batch="$1"
  local buffer="$2"
  local tag="b${batch}_buf${buffer}"
  local out="${BENCH_ROOT}/${tag}.jsonl"
  local case_log="${BENCH_ROOT}/${tag}.log"

  rm -f "${out}" "${case_log}"
  echo "==== case ${tag} start $(date -Is) ====" | tee -a "${SUMMARY}"
  docker run --rm \
    --name "${SESSION}_${tag}" \
    --gpus "device=0" \
    --shm-size 8g \
    --ipc=host \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e HF_HOME="${REMOTE_ROOT}/hf-cache" \
    -e HF_HUB_CACHE="${REMOTE_ROOT}/hf-cache/hub" \
    -e TRANSFORMERS_CACHE="${REMOTE_ROOT}/hf-cache/transformers" \
    -e PYTHONPATH="${REPO_ROOT}/scripts" \
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
    -v "${REPO_ROOT}:${REPO_ROOT}" \
    -w "${REPO_ROOT}" \
    "${IMAGE}" \
    python3 scripts/research_sae_m130_st_embed_jsonl.py \
      --input "${BENCH_INPUT}" \
      --output "${out}" \
      --model-id "${PPLX_MODEL_ID}" \
      --batch-size "${batch}" \
      --encode-buffer-size "${buffer}" \
      --device cuda \
      --trust-remote-code \
      --max-seq-length "${PPLX_MAX_SEQ_LENGTH}" \
      --max-text-chars "${PPLX_MAX_TEXT_CHARS}" \
      --progress-every 8192 \
    2>&1 | tee "${case_log}"

  tail -n 1 "${case_log}" | sed "s/^/${tag} /" | tee -a "${SUMMARY}"
  echo "==== case ${tag} done $(date -Is) ====" | tee -a "${SUMMARY}"
}

for case in ${CASES}; do
  batch="${case%%:*}"
  buffer="${case##*:}"
  run_case "${batch}" "${buffer}"
done

echo "==== PPLX batch probe done $(date -Is) ====" | tee -a "${SUMMARY}"
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT=$(printf '%q' "${REMOTE_ROOT}") REPO_ROOT=$(printf '%q' "${REPO_ROOT}") IMAGE=$(printf '%q' "${IMAGE}") INPUT=$(printf '%q' "${INPUT}") BENCH_ROOT=$(printf '%q' "${BENCH_ROOT}") SESSION=$(printf '%q' "${SESSION}") SAMPLE_ROWS=$(printf '%q' "${SAMPLE_ROWS}") PPLX_MODEL_ID=$(printf '%q' "${PPLX_MODEL_ID}") PPLX_MAX_SEQ_LENGTH=$(printf '%q' "${PPLX_MAX_SEQ_LENGTH}") PPLX_MAX_TEXT_CHARS=$(printf '%q' "${PPLX_MAX_TEXT_CHARS}") CASES=$(printf '%q' "${CASES}") bash $(printf '%q' "${HOST_SCRIPT}") 2>&1 | tee $(printf '%q' "${LOG_PATH}")"

PID="$(tmux list-panes -t "${SESSION}" -F '#{pane_pid}' | head -n 1)"
echo "started ${SESSION}"
echo "pid=${PID}"
echo "log=${LOG_PATH}"
echo "bench_root=${BENCH_ROOT}"
echo "host_script=${HOST_SCRIPT}"
REMOTE
