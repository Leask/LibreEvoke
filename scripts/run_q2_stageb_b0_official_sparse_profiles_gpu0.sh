#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B0 frozen M310-style sparse full-corpus smoke on GPU0.
#
# This wrapper evaluates sparse_dot + BM25 surfaces on the three M310 official
# roots. It does not include latent_m310 in the full-corpus scorer, so treat it
# as a sparse-side approximation of the Stage-B combined scorer.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b0-a1-frozen-official-sparse-profiles-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"

A1_CHECKPOINT="${A1_CHECKPOINT:-${RUNS_ROOT}/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt}"
CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"

TOP_K="${TOP_K:-100}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SPARSE_SEARCH_BATCH_SIZE="${SPARSE_SEARCH_BATCH_SIZE:-256}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-64}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-96}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-64}"

# Keep the historical official/M311 smoke DF cap for comparability.
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
BM25_SAE_FUSION_MODE="${BM25_SAE_FUSION_MODE:-additive}"
DEVICE="${DEVICE:-cuda}"
WRITE_RANKINGS="${WRITE_RANKINGS:-0}"
FORCE="${FORCE:-0}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${A1_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

for dataset in ${DATASETS}; do
  for path in \
    "${CORPUS_BASE}/${dataset}/documents.jsonl" \
    "${CORPUS_BASE}/${dataset}/queries.jsonl" \
    "${CORPUS_BASE}/${dataset}/quality_qrels.json"
  do
    if [[ ! -s "${path}" ]]; then
      echo "missing corpus input: ${path}" >&2
      exit 1
    fi
  done
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q2 Stage-B B0 official sparse profile smoke start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "checkpoint=${A1_CHECKPOINT}"
echo "corpus_base=${CORPUS_BASE}"
echo "datasets=${DATASETS}"
echo "qk=${QUERY_ACTIVE_K} dk=${DOC_ACTIVE_K}"
echo "encode_qk=${ENCODE_QUERY_FEATURE_K} encode_dk=${ENCODE_DOC_FEATURE_K}"
echo "max_df_ratio=${MAX_DF_RATIO}"
echo "fusion_mode=${BM25_SAE_FUSION_MODE}"
echo "log=${LOG_PATH}"

mkdir -p "${OUTPUT_DIR}/_bm25_cache"

run_dataset() {
  local dataset="\$1"
  local corpus_root="${CORPUS_BASE}/\${dataset}"
  local work_root="${OUTPUT_DIR}/\${dataset}"
  local eval_json="\${work_root}/eval/m110_full_corpus_index_eval.json"
  local cache_dir="${OUTPUT_DIR}/_bm25_cache/\${dataset}"
  local container="${SESSION_NAME}_\${dataset}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${eval_json}" ]]; then
    echo "== \$(date -Is) skip completed dataset=\${dataset} =="
    return
  fi

  echo "== \$(date -Is) start dataset=\${dataset} =="
  mkdir -p "\${work_root}/eval" "\${cache_dir}"
  docker rm -f "\${container}" >/dev/null 2>&1 || true

  local rankings_arg=
  if [[ "${WRITE_RANKINGS}" == "1" ]]; then
    rankings_arg=--write-rankings
  fi

  docker run --rm \
    --name "\${container}" \
    --gpus device=0 \
    --ipc=host \
    --shm-size 8g \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e PYTHONPATH=/workspace/scripts:/diffsae-codex/src \
    -v "${REPO_ROOT}":/workspace \
    -v "${DIFFSAE_ROOT}":/diffsae-codex \
    -v "${REMOTE_ROOT}":"${REMOTE_ROOT}" \
    -w /workspace \
    "${IMAGE}" \
    bash -lc "
set -Eeuo pipefail
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
  --corpus-root '\${corpus_root}' \
  --checkpoint '${A1_CHECKPOINT}' \
  --output-dir '\${work_root}/eval' \
  --bm25-cache '\${cache_dir}/bm25_index_cache.pkl' \
  --score-fusion-sae-weight 1.0 \
  --score-fusion-bm25-weight 0.75 \
  --bm25-sae-fusion-mode '${BM25_SAE_FUSION_MODE}' \
  --bm25-sae-fixed-policy sparse_only:additive:0.0:0 \
  --bm25-sae-fixed-policy sparse_bm25046:additive:0.46:100 \
  --bm25-sae-fixed-policy sparse_bm25075:additive:0.75:100 \
  --doc-active-k '${DOC_ACTIVE_K}' \
  --query-active-k '${QUERY_ACTIVE_K}' \
  --encode-doc-feature-k '${ENCODE_DOC_FEATURE_K}' \
  --encode-query-feature-k '${ENCODE_QUERY_FEATURE_K}' \
  --max-df-ratio '${MAX_DF_RATIO}' \
  --top-k '${TOP_K}' \
  --doc-batch-size '${DOC_BATCH_SIZE}' \
  --query-batch-size '${QUERY_BATCH_SIZE}' \
  --sparse-search-batch-size '${SPARSE_SEARCH_BATCH_SIZE}' \
  --device '${DEVICE}' \
  \${rankings_arg}
"
  echo "== \$(date -Is) done dataset=\${dataset} =="
}

for dataset in ${DATASETS}; do
  run_dataset "\${dataset}"
done

python3 - <<'PY'
import json
from pathlib import Path

root = Path("${OUTPUT_DIR}")
datasets = "${DATASETS}".split()
metric_keys = [
    "sae",
    "bm25_sae_policy_sparse_only",
    "bm25_sae_policy_sparse_bm25046",
    "bm25_sae_policy_sparse_bm25075",
    "bm25_sae_score_fusion",
    "bm25",
    "dense",
]
metric_names = ["mrr@20", "ndcg@10", "recall@100", "map@100"]
rows = []
for dataset in datasets:
    path = root / dataset / "eval" / "m110_full_corpus_index_eval.json"
    if not path.exists():
        rows.append({
            "dataset": dataset,
            "status": "missing",
            "path": str(path),
        })
        continue
    payload = json.loads(path.read_text())
    metrics = payload["metrics"]
    row = {
        "dataset": dataset,
        "status": "ok",
        "path": str(path),
        "documents": payload["data"]["documents_with_embeddings"],
        "queries": payload["data"]["queries_with_embedding_and_relevance"],
        "diagnostics": payload["diagnostics"],
    }
    for key in metric_keys:
        if key in metrics:
            row[key] = metrics[key]
    rows.append(row)

macro = {}
for key in metric_keys:
    values_by_metric = {}
    for metric in metric_names:
        values = [
            row[key][metric]
            for row in rows
            if row.get("status") == "ok"
            and key in row
            and metric in row[key]
        ]
        if values:
            values_by_metric[metric] = sum(values) / len(values)
    if values_by_metric:
        macro[key] = values_by_metric

summary = {
    "notes": [
        "M110 sparse evaluator scores sparse_dot + BM25 only; latent_m310 is not included.",
        "bm25_sae_policy_sparse_bm25046 approximates B-low sparse/BM25 side with latent omitted.",
        "bm25_sae_policy_sparse_bm25075 approximates B-m310 sparse/BM25 side with latent omitted.",
        "MAX_DF_RATIO keeps the historical official/M311 smoke cap for comparability.",
    ],
    "macro": macro,
    "rows": rows,
}
(root / "b0_official_sparse_profile_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "==== Q2 Stage-B B0 official sparse profile smoke done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
