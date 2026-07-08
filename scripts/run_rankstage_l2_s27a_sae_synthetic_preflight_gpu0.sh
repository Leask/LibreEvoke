#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

DATASET="${DATASET:-scidocs}"
M150_BEIR_ROOT="${M150_BEIR_ROOT:-${RUNS_ROOT}/m150-beir-full-pplx}"
EMBEDDING_ROOT="${EMBEDDING_ROOT:-${M150_BEIR_ROOT}/${DATASET}}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s27a-sae-synthetic-${DATASET}-preflight_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s27a_sae_synthetic_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-data-v1/${RUN_NAME}}"
CANDIDATE_ROOT="${CANDIDATE_ROOT:-${OUTPUT_ROOT}/candidate_roots/${DATASET}_m6e_sae_top20}"
MANIFEST_ROOT="${MANIFEST_ROOT:-${OUTPUT_ROOT}/manifest}"
MANIFEST_NAME="${MANIFEST_NAME:-rankstage_l2_s27a_sae_synthetic_manifest.json}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

CANDIDATE_K="${CANDIDATE_K:-20}"
RETRIEVAL_TOP_K="${RETRIEVAL_TOP_K:-20}"
SPLIT="${SPLIT:-train}"
MAX_QUERIES="${MAX_QUERIES:-128}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SPARSE_SEARCH_BATCH_SIZE="${SPARSE_SEARCH_BATCH_SIZE:-256}"
SPARSE_INDEX_BACKEND="${SPARSE_INDEX_BACKEND:-auto}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-0}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-0}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-0}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-0}"
MAX_DF_RATIO="${MAX_DF_RATIO:-1.0}"
ROW_WEIGHT="${ROW_WEIGHT:-1.0}"
SOURCE_FAMILY="${SOURCE_FAMILY:-rankstage_l2_s27a_m6e_sae_teacher_synthetic_${DATASET}}"
SURFACE="${SURFACE:-s27a_${DATASET}_m6e_sae_top20}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${CANDIDATE_ROOT}/candidate_rows.jsonl" && -s "${MANIFEST_ROOT}/${MANIFEST_NAME}" ]]; then
  echo "completed output exists: ${CANDIDATE_ROOT}" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${EMBEDDING_ROOT}/documents.jsonl" \
  "${EMBEDDING_ROOT}/queries.jsonl" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/build_rankstage_l2_sae_synthetic_candidate_root.py" \
  "${REPO_ROOT}/scripts/build_rankstage_l_manifest.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail
mkdir -p "${OUTPUT_ROOT}" "${MANIFEST_ROOT}"
echo "==== RankStage-L2 S27a SAE synthetic preflight start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "dataset=${DATASET}"
echo "embedding_root=${EMBEDDING_ROOT}"
echo "candidate_root=${CANDIDATE_ROOT}"
echo "manifest=${MANIFEST_ROOT}/${MANIFEST_NAME}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} retrieval_top_k=${RETRIEVAL_TOP_K} split=${SPLIT} max_queries=${MAX_QUERIES}"
echo "source=retrieval=M6E_SAE, not BM25"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

container="${SESSION_NAME}_build"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true
docker run --rm \\
  --name "\${container}" \\
  --gpus "device=0" \\
  --shm-size 8g \\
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
  "${IMAGE}" \\
  bash -lc "
set -Eeuo pipefail
python3 scripts/build_rankstage_l2_sae_synthetic_candidate_root.py \\
  --embedding-root '${EMBEDDING_ROOT}' \\
  --checkpoint '${INIT_CHECKPOINT}' \\
  --output-root '${CANDIDATE_ROOT}' \\
  --candidate-k '${CANDIDATE_K}' \\
  --retrieval-top-k '${RETRIEVAL_TOP_K}' \\
  --split '${SPLIT}' \\
  --max-queries '${MAX_QUERIES}' \\
  --source-family '${SOURCE_FAMILY}' \\
  --row-weight '${ROW_WEIGHT}' \\
  --doc-batch-size '${DOC_BATCH_SIZE}' \\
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
  --surface-root '${SURFACE}=${CANDIDATE_ROOT}'
"

echo "==== RankStage-L2 S27a SAE synthetic preflight done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "candidate_root=${CANDIDATE_ROOT}"
echo "manifest=${MANIFEST_ROOT}/${MANIFEST_NAME}"
