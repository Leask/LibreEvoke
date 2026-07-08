#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
SAE_IMAGE="${SAE_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
QWEN_IMAGE="${QWEN_IMAGE:-q1-pplx-embed:st}"
DOCKER_USER="${DOCKER_USER:-$(id -u):$(id -g)}"

DATASET="${DATASET:-nq}"
M150_BEIR_ROOT="${M150_BEIR_ROOT:-${RUNS_ROOT}/m150-beir-full-pplx}"
EMBEDDING_ROOT="${EMBEDDING_ROOT:-${M150_BEIR_ROOT}/${DATASET}}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
MODEL_ID="${MODEL_ID:-Qwen3-Reranker-4B-fixedtok-s27c}"
MODEL_PATH="${MODEL_PATH:-/data/public/models/huggingface/hub/models--Qwen--Qwen3-Reranker-4B/snapshots/22e683669bc0f0bd69640a1354a6d0aebcfeede5}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s27c-sae-synthetic-${DATASET}-train-full_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s27c_sae_synthetic_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/${RUN_NAME}}"
SAE_CANDIDATE_ROOT="${SAE_CANDIDATE_ROOT:-${OUTPUT_ROOT}/candidate_roots/${DATASET}_m6e_sae_top20_unlabeled}"
MANIFEST_ROOT="${MANIFEST_ROOT:-${OUTPUT_ROOT}/manifest}"
MANIFEST_NAME="${MANIFEST_NAME:-rankstage_l2_s27c_sae_synthetic_manifest.json}"
MANIFEST="${MANIFEST_ROOT}/${MANIFEST_NAME}"
SCORE_ROOT="${SCORE_ROOT:-${OUTPUT_ROOT}/score}"
PSEUDO_ROOT="${PSEUDO_ROOT:-${OUTPUT_ROOT}/candidate_roots/${DATASET}_m6e_sae_top20_qwen_pseudo}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

CANDIDATE_K="${CANDIDATE_K:-20}"
RETRIEVAL_TOP_K="${RETRIEVAL_TOP_K:-20}"
SPLIT="${SPLIT:-train}"
MAX_QUERIES="${MAX_QUERIES:-0}"
MAX_QUERIES_PER_SURFACE="${MAX_QUERIES_PER_SURFACE:-${MAX_QUERIES}}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
STREAM_DOCS="${STREAM_DOCS:-1}"
DOC_STREAM_CHUNK_SIZE="${DOC_STREAM_CHUNK_SIZE:-32768}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SPARSE_SEARCH_BATCH_SIZE="${SPARSE_SEARCH_BATCH_SIZE:-256}"
SPARSE_INDEX_BACKEND="${SPARSE_INDEX_BACKEND:-auto}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-0}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-0}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-0}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-0}"
MAX_DF_RATIO="${MAX_DF_RATIO:-1.0}"
ROW_WEIGHT="${ROW_WEIGHT:-1.0}"
SOURCE_FAMILY="${SOURCE_FAMILY:-rankstage_l2_s27c_m6e_sae_teacher_synthetic_${DATASET}}"
SURFACE="${SURFACE:-s27c_${DATASET}_m6e_sae_top20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_LENGTH="${MAX_LENGTH:-512}"
TORCH_DTYPE="${TORCH_DTYPE:-float16}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
PAD_TO_MULTIPLE_OF="${PAD_TO_MULTIPLE_OF:-8}"
GLOBAL_PAIR_BATCHING="${GLOBAL_PAIR_BATCHING:-1}"
GLOBAL_PAIR_QUERY_CHUNK_SIZE="${GLOBAL_PAIR_QUERY_CHUNK_SIZE:-256}"
PAIR_BATCH_TOKEN_BUDGET="${PAIR_BATCH_TOKEN_BUDGET:-24576}"
WRITE_LONG_SCORES="${WRITE_LONG_SCORES:-0}"
TEACHER_PSEUDO_POSITIVE_K="${TEACHER_PSEUDO_POSITIVE_K:-1}"
if [[ "${STREAM_DOCS}" != "1" ]]; then
  echo "STREAM_DOCS=0 is not supported by this large-data runner; use the builder directly for non-streaming runs." >&2
  exit 1
fi

SUBSET_LABEL="qall"
if [[ "${MAX_QUERIES_PER_SURFACE}" -gt 0 ]]; then
  SUBSET_LABEL="q${MAX_QUERIES_PER_SURFACE}"
fi
SCORE_LABEL="${MODEL_ID}_top${CANDIDATE_K}_${SPLIT}_${SUBSET_LABEL}_smoke"
SCORE_LABEL="${SCORE_LABEL//\//_}"
SCORE_FILE="${SCORE_ROOT}/${SCORE_LABEL}.scores.jsonl"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${PSEUDO_ROOT}/candidate_rows.jsonl" ]]; then
  echo "completed output exists: ${PSEUDO_ROOT}" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${EMBEDDING_ROOT}/documents.jsonl" \
  "${EMBEDDING_ROOT}/queries.jsonl" \
  "${INIT_CHECKPOINT}" \
  "${MODEL_PATH}" \
  "${REPO_ROOT}/scripts/build_rankstage_l2_sae_synthetic_candidate_root.py" \
  "${REPO_ROOT}/scripts/build_rankstage_l_manifest.py" \
  "${REPO_ROOT}/scripts/score_rankstage_l_teacher.py" \
  "${REPO_ROOT}/scripts/build_rankstage_l_atom_candidate_root.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -e "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail
mkdir -p "${OUTPUT_ROOT}" "${MANIFEST_ROOT}" "${SCORE_ROOT}" "${SAE_CANDIDATE_ROOT}" "${PSEUDO_ROOT}"
echo "==== RankStage-L2 S27c SAE synthetic large start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "dataset=${DATASET}"
echo "embedding_root=${EMBEDDING_ROOT}"
echo "sae_candidate_root=${SAE_CANDIDATE_ROOT}"
echo "manifest=${MANIFEST}"
echo "score_file=${SCORE_FILE}"
echo "pseudo_root=${PSEUDO_ROOT}"
echo "checkpoint=${INIT_CHECKPOINT}"
echo "model_id=${MODEL_ID}"
echo "split=${SPLIT} max_queries=${MAX_QUERIES} max_queries_per_surface=${MAX_QUERIES_PER_SURFACE}"
echo "candidate_k=${CANDIDATE_K} retrieval_top_k=${RETRIEVAL_TOP_K}"
echo "stream_docs=${STREAM_DOCS} doc_stream_chunk_size=${DOC_STREAM_CHUNK_SIZE}"
echo "qwen_batch_size=${BATCH_SIZE} global_pair_batching=${GLOBAL_PAIR_BATCHING} global_pair_query_chunk_size=${GLOBAL_PAIR_QUERY_CHUNK_SIZE} pair_batch_token_budget=${PAIR_BATCH_TOKEN_BUDGET} write_long_scores=${WRITE_LONG_SCORES}"
echo "source=retrieval=M6E_SAE, not BM25"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

sae_container="${SESSION_NAME}_sae"
sae_container="\${sae_container//[^A-Za-z0-9_]/_}"
docker rm -f "\${sae_container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${sae_container}" \\
  --gpus "device=0" \\
  --shm-size 16g \\
  --ipc=host \\
  --ulimit memlock=-1 \\
  --ulimit stack=67108864 \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=0 \\
  -e PYTHONUNBUFFERED=1 \\
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -w "${REPO_ROOT}" \\
  "${SAE_IMAGE}" \\
  bash -lc "
set -Eeuo pipefail
python3 scripts/build_rankstage_l2_sae_synthetic_candidate_root.py \\
  --embedding-root '${EMBEDDING_ROOT}' \\
  --checkpoint '${INIT_CHECKPOINT}' \\
  --output-root '${SAE_CANDIDATE_ROOT}' \\
  --candidate-k '${CANDIDATE_K}' \\
  --retrieval-top-k '${RETRIEVAL_TOP_K}' \\
  --split '${SPLIT}' \\
  --max-queries '${MAX_QUERIES}' \\
  --source-family '${SOURCE_FAMILY}' \\
  --row-weight '${ROW_WEIGHT}' \\
  --doc-batch-size '${DOC_BATCH_SIZE}' \\
  --stream-docs \\
  --doc-stream-chunk-size '${DOC_STREAM_CHUNK_SIZE}' \\
  --query-batch-size '${QUERY_BATCH_SIZE}' \\
  --sparse-search-batch-size '${SPARSE_SEARCH_BATCH_SIZE}' \\
  --sparse-index-backend '${SPARSE_INDEX_BACKEND}' \\
  --doc-active-k '${DOC_ACTIVE_K}' \\
  --query-active-k '${QUERY_ACTIVE_K}' \\
  --encode-doc-feature-k '${ENCODE_DOC_FEATURE_K}' \\
  --encode-query-feature-k '${ENCODE_QUERY_FEATURE_K}' \\
  --max-df-ratio '${MAX_DF_RATIO}' \\
  --device cuda
python3 scripts/build_rankstage_l_manifest.py \\
  --output-root '${MANIFEST_ROOT}' \\
  --manifest-name '${MANIFEST_NAME}' \\
  --surface-root '${SURFACE}=${SAE_CANDIDATE_ROOT}'
"

qwen_container="${SESSION_NAME}_qwen"
qwen_container="\${qwen_container//[^A-Za-z0-9_]/_}"
docker rm -f "\${qwen_container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${qwen_container}" \\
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
  "${QWEN_IMAGE}" \\
  bash -lc "
set -Eeuo pipefail
python3 scripts/score_rankstage_l_teacher.py \\
  --manifest '${MANIFEST}' \\
  --output-root '${SCORE_ROOT}' \\
  --model-id '${MODEL_ID}' \\
  --model-path '${MODEL_PATH}' \\
  --split '${SPLIT}' \\
  --top-k '${CANDIDATE_K}' \\
  --max-queries-per-surface '${MAX_QUERIES_PER_SURFACE}' \\
  --batch-size '${BATCH_SIZE}' \\
  --max-length '${MAX_LENGTH}' \\
  --backend causal_yes_no \\
  --device cuda \\
  --torch-dtype '${TORCH_DTYPE}' \\
  --attn-implementation '${ATTN_IMPLEMENTATION}' \\
  --pad-to-multiple-of '${PAD_TO_MULTIPLE_OF}' \\
  $(if [[ "${GLOBAL_PAIR_BATCHING}" == "1" ]]; then printf '%s' "--global-pair-batching --global-pair-query-chunk-size '${GLOBAL_PAIR_QUERY_CHUNK_SIZE}' --pair-batch-token-budget '${PAIR_BATCH_TOKEN_BUDGET}'"; fi) \\
  $(if [[ "${WRITE_LONG_SCORES}" != "1" ]]; then printf '%s' "--no-write-long-scores"; fi) \\
  --m150-root '${M150_BEIR_ROOT}' \\
  --resume \\
  --flush-every 25
python3 scripts/build_rankstage_l_atom_candidate_root.py \\
  --manifest '${MANIFEST}' \\
  --score-file '${SCORE_FILE}' \\
  --embedding-root '${EMBEDDING_ROOT}' \\
  --output-root '${PSEUDO_ROOT}' \\
  --split '${SPLIT}' \\
  --candidate-k '${CANDIDATE_K}' \\
  --source-family 'rankstage_l2_s27c_m6e_sae_qwen_teacher_pseudo_${DATASET}' \\
  --row-weight-mode source \\
  --teacher-pseudo-labels when_no_positive \\
  --teacher-pseudo-positive-k '${TEACHER_PSEUDO_POSITIVE_K}' \\
  --missing-score-action fail \\
  --missing-embedding-action fail
"

echo "==== RankStage-L2 S27c SAE synthetic large done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "sae_candidate_root=${SAE_CANDIDATE_ROOT}"
echo "score_file=${SCORE_FILE}"
echo "pseudo_root=${PSEUDO_ROOT}"
