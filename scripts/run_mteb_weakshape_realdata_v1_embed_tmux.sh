#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
PYTHON="${PYTHON:-/home/huoju/venvs/te-cu13/bin/python}"
HF_HOME="${HF_HOME:-${REMOTE_ROOT}/hf_cache}"
HF_MODULES_CACHE="${HF_MODULES_CACHE:-${HF_HOME}/modules}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"

RUN_NAME="${RUN_NAME:-ii42-mteb-weakshape-realdata-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}_embed}"
ROOT="${ROOT:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
MODEL_ID="${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-16}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE:-128}"
DEVICE="${DEVICE:-cuda}"
MAX_TEXT_CHARS="${MAX_TEXT_CHARS:-6000}"
FORCE_SESSION="${FORCE_SESSION:-0}"

mkdir -p \
  "${LOG_ROOT}" \
  "${HF_HOME}" \
  "${HF_MODULES_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${TRANSFORMERS_CACHE}"

for required_path in \
  "${PYTHON}" \
  "${REPO_ROOT}/scripts/research_sae_m130_st_embed_jsonl.py" \
  "${REPO_ROOT}/scripts/research_sae_beir_weakshape_realdata_root.py" \
  "${ROOT}/train/documents.input.jsonl" \
  "${ROOT}/train/queries.input.jsonl" \
  "${ROOT}/dev/documents.input.jsonl" \
  "${ROOT}/dev/queries.input.jsonl"
do
  if [[ ! -e "${required_path}" ]]; then
    echo "missing required path: ${required_path}" >&2
    exit 1
  fi
done

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  if [[ "${FORCE_SESSION}" != "1" ]]; then
    exit 1
  fi
fi

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"

REPO_ROOT="${REPO_ROOT}"
ROOT="${ROOT}"
PYTHON="${PYTHON}"
MODEL_ID="${MODEL_ID}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE}"
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE}"
DEVICE="${DEVICE}"
MAX_TEXT_CHARS="${MAX_TEXT_CHARS}"

cd "\${REPO_ROOT}"

echo "==== weakshape realdata embedding start \$(date -Is) ===="
echo "root=\${ROOT}"
echo "model_id=\${MODEL_ID}"
echo "device=\${DEVICE}"
echo "doc_batch_size=\${DOC_BATCH_SIZE} query_batch_size=\${QUERY_BATCH_SIZE} encode_buffer_size=\${ENCODE_BUFFER_SIZE}"
echo "max_text_chars=\${MAX_TEXT_CHARS}"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"

for split in train dev; do
  echo "== \$(date -Is) embed documents split=\${split} =="
  "\${PYTHON}" scripts/research_sae_m130_st_embed_jsonl.py \
    --input "\${ROOT}/\${split}/documents.input.jsonl" \
    --output "\${ROOT}/\${split}/documents.jsonl" \
    --model-id "\${MODEL_ID}" \
    --device "\${DEVICE}" \
    --batch-size "\${DOC_BATCH_SIZE}" \
    --encode-buffer-size "\${ENCODE_BUFFER_SIZE}" \
    --max-text-chars "\${MAX_TEXT_CHARS}" \
    --trust-remote-code \
    --resume \
    --progress-every 1000

  echo "== \$(date -Is) embed queries split=\${split} =="
  "\${PYTHON}" scripts/research_sae_m130_st_embed_jsonl.py \
    --input "\${ROOT}/\${split}/queries.input.jsonl" \
    --output "\${ROOT}/\${split}/queries.jsonl" \
    --model-id "\${MODEL_ID}" \
    --device "\${DEVICE}" \
    --batch-size "\${QUERY_BATCH_SIZE}" \
    --encode-buffer-size "\${ENCODE_BUFFER_SIZE}" \
    --max-text-chars "\${MAX_TEXT_CHARS}" \
    --trust-remote-code \
    --resume \
    --progress-every 1000
done

echo "== \$(date -Is) refresh candidate dense_scores =="
"\${PYTHON}" scripts/research_sae_beir_weakshape_realdata_root.py \
  --mode refresh-dense \
  --output-root "\${ROOT}"

echo "==== weakshape realdata embedding done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"

echo "starting tmux session ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' > '${LOG_PATH}' 2>&1"
