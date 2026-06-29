#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUN_ROOT="${RUN_ROOT:-${REMOTE_ROOT}/runs/ii42-rlt-sae-q1-data-mined-hard-v1}"
TEXT_ROOT="${TEXT_ROOT:-${RUN_ROOT}/text_candidate_roots_h160_clean}"
OUT_ROOT="${OUT_ROOT:-${RUN_ROOT}/embedded_candidate_roots_h160_clean_regen_20260624}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_embed_scripts}"
SESSION="${SESSION:-q1_h160_embed_regen_gpu0_v1}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

DOC_BATCH="${DOC_BATCH:?set DOC_BATCH from benchmark recommendation}"
QUERY_BATCH="${QUERY_BATCH:?set QUERY_BATCH from benchmark recommendation}"
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE:?set ENCODE_BUFFER_SIZE from benchmark recommendation}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:?set MAX_SEQ_LENGTH from benchmark recommendation}"
MAX_TEXT_CHARS="${MAX_TEXT_CHARS:?set MAX_TEXT_CHARS from benchmark recommendation}"

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  RUN_ROOT="${RUN_ROOT}" \
  TEXT_ROOT="${TEXT_ROOT}" \
  OUT_ROOT="${OUT_ROOT}" \
  LOG_ROOT="${LOG_ROOT}" \
  SCRIPT_ROOT="${SCRIPT_ROOT}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  DOC_BATCH="${DOC_BATCH}" \
  QUERY_BATCH="${QUERY_BATCH}" \
  ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE}" \
  MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH}" \
  MAX_TEXT_CHARS="${MAX_TEXT_CHARS}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

mkdir -p "${OUT_ROOT}" "${LOG_ROOT}"
if tmux has-session -t "${SESSION}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  exit 1
fi
if [[ -s "${OUT_ROOT}/manifest.json" ]]; then
  echo "completed output manifest exists: ${OUT_ROOT}/manifest.json" >&2
  exit 1
fi
for path in \
  "${SCRIPT_ROOT}/run_q1_mined_hard_v1_h160_embed_gpu0.sh" \
  "${TEXT_ROOT}/q1_train_text_candidate_root/documents.jsonl" \
  "${TEXT_ROOT}/q1_train_text_candidate_root/queries.jsonl" \
  "${TEXT_ROOT}/q1_gate_dev_text_candidate_root/documents.jsonl" \
  "${TEXT_ROOT}/q1_heldout_text_candidate_root/documents.jsonl"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

cat >"${OUT_ROOT}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF
# Training Data: Do Not Delete

This directory contains regenerated Q1-Data / H160 clean PPLX embeddings for
the Qa sparse-dot-first training series.

- Artifact: Q1-DATA-MINED-HARD-H160-CLEAN-PPLX-EMBEDDED-CANDIDATE-ROOTS
- Generated on: $(date -Is)
- Source text root: ${TEXT_ROOT}
- Output root: ${OUT_ROOT}
- GPU policy: generated on remote GPU0 only
- Model: perplexity-ai/pplx-embed-v1-0.6B via SentenceTransformer
- Document batch: ${DOC_BATCH}
- Query batch: ${QUERY_BATCH}
- Encode buffer size: ${ENCODE_BUFFER_SIZE}
- Max sequence length: ${MAX_SEQ_LENGTH}
- Max text chars: ${MAX_TEXT_CHARS}

Do not delete this directory without explicitly confirming that all dependent
Qa/Q1/Q2 training roots, checkpoints, reports, and manifests no longer need it.
EOF
touch "${OUT_ROOT}/.TRAINING_DATA_DO_NOT_DELETE"

echo "==== Q1 H160 embedding regeneration start $(date -Is) ===="
echo "out_root=${OUT_ROOT}"
echo "text_root=${TEXT_ROOT}"
echo "doc_batch=${DOC_BATCH}"
echo "query_batch=${QUERY_BATCH}"
echo "encode_buffer_size=${ENCODE_BUFFER_SIZE}"
echo "max_seq_length=${MAX_SEQ_LENGTH}"
echo "max_text_chars=${MAX_TEXT_CHARS}"
echo "log_path=${LOG_PATH}"

RUN_BENCH=0 \
TEXT_ROOT="${TEXT_ROOT}" \
OUT_ROOT="${OUT_ROOT}" \
LOG_PATH="${LOG_PATH}.inner" \
DOC_BATCH="${DOC_BATCH}" \
QUERY_BATCH="${QUERY_BATCH}" \
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE}" \
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH}" \
MAX_TEXT_CHARS="${MAX_TEXT_CHARS}" \
bash "${SCRIPT_ROOT}/run_q1_mined_hard_v1_h160_embed_gpu0.sh"

cat >>"${OUT_ROOT}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF

Generation completed on: $(date -Is)
Top-level manifest: ${OUT_ROOT}/manifest.json
EOF
echo "==== Q1 H160 embedding regeneration done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' RUN_ROOT='${RUN_ROOT}' TEXT_ROOT='${TEXT_ROOT}' \
OUT_ROOT='${OUT_ROOT}' SCRIPT_ROOT='${SCRIPT_ROOT}' LOG_PATH='${LOG_PATH}' \
DOC_BATCH='${DOC_BATCH}' QUERY_BATCH='${QUERY_BATCH}' \
ENCODE_BUFFER_SIZE='${ENCODE_BUFFER_SIZE}' MAX_SEQ_LENGTH='${MAX_SEQ_LENGTH}' \
MAX_TEXT_CHARS='${MAX_TEXT_CHARS}' bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "output=${OUT_ROOT}"
echo "host_script=${HOST_SCRIPT}"
REMOTE
