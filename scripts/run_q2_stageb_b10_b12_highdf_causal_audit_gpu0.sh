#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B10/B11/B12 no-update high-DF causal audit on GPU0.
#
# This launcher does not train. It evaluates fixed/dynamic head atom masks and
# B5-first candidate-generation-vs-rerank ablations in a detached tmux session.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${REMOTE_ROOT}/q2_stagea_simplea13_lt_work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b10-b12-highdf-causal-audit-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"

B5_RUN="${B5_RUN:-ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1}"
B2_RUN="${B2_RUN:-ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1}"

CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-b5_step1500,${RUNS_ROOT}/${B5_RUN}/bm25sae_stageb_step1500.pt,0.75 b2_step6000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step6000.pt,0.75 b5_step2500,${RUNS_ROOT}/${B5_RUN}/bm25sae_stageb_step2500.pt,0.75}"
CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"

ATOM_SETS="${ATOM_SETS:-H2:3271,13090 H4:3271,10410,11760,13090}"
DYNAMIC_THRESHOLDS="${DYNAMIC_THRESHOLDS:-0.10 0.12 0.15}"
SINGLE_ATOMS="${SINGLE_ATOMS:-3271 10410 11760 13090}"
RUN_B11_LABELS="${RUN_B11_LABELS:-b5_step1500}"
B11_ATOM_SET="${B11_ATOM_SET:-H4}"

TOP_K="${TOP_K:-1000}"
METRIC_TOP_K="${METRIC_TOP_K:-100}"
RERANK_CANDIDATE_K="${RERANK_CANDIDATE_K:-1000}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SPARSE_SEARCH_BATCH_SIZE="${SPARSE_SEARCH_BATCH_SIZE:-256}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-64}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-96}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-64}"

LATENT_BM25_K1="${LATENT_BM25_K1:-1.2}"
LATENT_BM25_B="${LATENT_BM25_B:-0.0}"
LATENT_BM25_IDF_GAMMA="${LATENT_BM25_IDF_GAMMA:-1.0}"
LATENT_BM25_TF_TRANSFORM="${LATENT_BM25_TF_TRANSFORM:-binary}"
LATENT_BM25_QUERY_TRANSFORM="${LATENT_BM25_QUERY_TRANSFORM:-raw}"
LATENT_BM25_LENGTH_MODE="${LATENT_BM25_LENGTH_MODE:-l0}"
BM25_LATENT_FUSION_MODE="${BM25_LATENT_FUSION_MODE:-additive}"
M310_LATENT_WEIGHT="${M310_LATENT_WEIGHT:-1.0}"
M310_SPARSE_WEIGHT="${M310_SPARSE_WEIGHT:-1.0}"

DEVICE="${DEVICE:-cuda}"
SKIP_SPARSE="${SKIP_SPARSE:-0}"
FORCE="${FORCE:-0}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_q2_highdf_causal_audit.py" \
  "${REPO_ROOT}/scripts/research_sae_m311_full_corpus_latent_bm25_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint bm25_weight <<<"${spec}"
  if [[ -z "${label}" || -z "${checkpoint}" || -z "${bm25_weight}" ]]; then
    echo "bad CHECKPOINT_SPECS entry: ${spec}" >&2
    exit 1
  fi
  if [[ ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint for ${label}: ${checkpoint}" >&2
    exit 1
  fi
done

for dataset in ${DATASETS}; do
  for name in documents.jsonl queries.jsonl quality_qrels.json; do
    if [[ ! -s "${CORPUS_BASE}/${dataset}/${name}" ]]; then
      echo "missing corpus input: ${CORPUS_BASE}/${dataset}/${name}" >&2
      exit 1
    fi
  done
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q2 Stage-B B10/B11/B12 high-DF causal audit start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "repo_root=${REPO_ROOT}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "datasets=${DATASETS}"
echo "atom_sets=${ATOM_SETS}"
echo "dynamic_thresholds=${DYNAMIC_THRESHOLDS}"
echo "single_atoms=${SINGLE_ATOMS}"
echo "run_b11_labels=${RUN_B11_LABELS}"
echo "b11_atom_set=${B11_ATOM_SET}"
echo "qk=${QUERY_ACTIVE_K} dk=${DOC_ACTIVE_K}"
echo "top_k=${TOP_K} metric_top_k=${METRIC_TOP_K}"
echo "skip_sparse=${SKIP_SPARSE}"
echo "log=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/_bm25_cache"

if [[ "${FORCE}" != "1" && -s "${OUTPUT_DIR}/q2_highdf_causal_audit.json" ]]; then
  echo "existing output found and FORCE!=1: ${OUTPUT_DIR}/q2_highdf_causal_audit.json"
  exit 0
fi

checkpoint_args=()
for spec in ${CHECKPOINT_SPECS}; do
  checkpoint_args+=(--checkpoint-spec "\${spec}")
done

corpus_args=()
for dataset in ${DATASETS}; do
  corpus_args+=(--corpus-root "${CORPUS_BASE}/\${dataset}")
done

atom_args=()
for spec in ${ATOM_SETS}; do
  atom_args+=(--atom-set "\${spec}")
done

dynamic_args=()
for threshold in ${DYNAMIC_THRESHOLDS}; do
  dynamic_args+=(--dynamic-threshold "\${threshold}")
done

single_atom_args=()
for atom in ${SINGLE_ATOMS}; do
  single_atom_args+=(--single-atom "\${atom}")
done

b11_args=()
for label in ${RUN_B11_LABELS}; do
  b11_args+=(--run-b11-label "\${label}")
done

skip_sparse_arg=()
if [[ "${SKIP_SPARSE}" == "1" ]]; then
  skip_sparse_arg=(--skip-sparse)
fi

docker rm -f "${SESSION_NAME}_audit" >/dev/null 2>&1 || true
docker run --rm \
  --name "${SESSION_NAME}_audit" \
  --gpus device=0 \
  --ipc=host \
  --shm-size 8g \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH=/workspace/scripts:/diffsae-codex/src \
  -v "${REPO_ROOT}":/workspace \
  -v "${DIFFSAE_ROOT}":/diffsae-codex \
  -v "${REMOTE_ROOT}":"${REMOTE_ROOT}" \
  -w /workspace \
  "${IMAGE}" \
  python3 scripts/research_sae_q2_highdf_causal_audit.py \
    "\${checkpoint_args[@]}" \
    "\${corpus_args[@]}" \
    "\${atom_args[@]}" \
    "\${dynamic_args[@]}" \
    "\${single_atom_args[@]}" \
    "\${b11_args[@]}" \
    "\${skip_sparse_arg[@]}" \
    --b11-atom-set "${B11_ATOM_SET}" \
    --output-json "${OUTPUT_DIR}/q2_highdf_causal_audit.json" \
    --output-md "${OUTPUT_DIR}/q2_highdf_causal_audit.md" \
    --bm25-cache-root "${OUTPUT_DIR}/_bm25_cache" \
    --top-k "${TOP_K}" \
    --metric-top-k "${METRIC_TOP_K}" \
    --rerank-candidate-k "${RERANK_CANDIDATE_K}" \
    --doc-batch-size "${DOC_BATCH_SIZE}" \
    --query-batch-size "${QUERY_BATCH_SIZE}" \
    --sparse-search-batch-size "${SPARSE_SEARCH_BATCH_SIZE}" \
    --doc-active-k "${DOC_ACTIVE_K}" \
    --query-active-k "${QUERY_ACTIVE_K}" \
    --encode-doc-feature-k "${ENCODE_DOC_FEATURE_K}" \
    --encode-query-feature-k "${ENCODE_QUERY_FEATURE_K}" \
    --latent-bm25-k1 "${LATENT_BM25_K1}" \
    --latent-bm25-b "${LATENT_BM25_B}" \
    --latent-bm25-idf-gamma "${LATENT_BM25_IDF_GAMMA}" \
    --latent-bm25-tf-transform "${LATENT_BM25_TF_TRANSFORM}" \
    --latent-bm25-query-transform "${LATENT_BM25_QUERY_TRANSFORM}" \
    --latent-bm25-length-mode "${LATENT_BM25_LENGTH_MODE}" \
    --bm25-latent-fusion-mode "${BM25_LATENT_FUSION_MODE}" \
    --m310-latent-weight "${M310_LATENT_WEIGHT}" \
    --m310-sparse-weight "${M310_SPARSE_WEIGHT}" \
    --device "${DEVICE}"

echo "==== Q2 Stage-B B10/B11/B12 high-DF causal audit done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
