#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B1 official sparse checkpoint sweep on GPU0.
#
# Evaluates selected B1 checkpoints with sparse_dot + BM25 approximation.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b1-official-sparse-checkpoint-sweep-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
SWEEP_LABEL="${SWEEP_LABEL:-Q2 Stage-B B1 official sparse checkpoint sweep}"
SUMMARY_FILENAME="${SUMMARY_FILENAME:-b1_official_sparse_checkpoint_sweep_summary.json}"

CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"

B1_LOW_RUN="${B1_LOW_RUN:-ii42-q2-stageb-b1-low-a1-h160-clean-ce-q64d96-b2000-v1}"
B1_M310_RUN="${B1_M310_RUN:-ii42-q2-stageb-b1-m310-a1-h160-clean-ce-q64d96-b2000-v1}"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-b1_low_step250,${RUNS_ROOT}/${B1_LOW_RUN}/bm25sae_stageb_step250.pt,0.46 b1_low_step1000,${RUNS_ROOT}/${B1_LOW_RUN}/bm25sae_stageb_step1000.pt,0.46 b1_low_step2000,${RUNS_ROOT}/${B1_LOW_RUN}/bm25sae_stageb_step2000.pt,0.46 b1_m310_step250,${RUNS_ROOT}/${B1_M310_RUN}/bm25sae_stageb_step250.pt,0.75 b1_m310_step500,${RUNS_ROOT}/${B1_M310_RUN}/bm25sae_stageb_step500.pt,0.75 b1_m310_step1000,${RUNS_ROOT}/${B1_M310_RUN}/bm25sae_stageb_step1000.pt,0.75 b1_m310_step2000,${RUNS_ROOT}/${B1_M310_RUN}/bm25sae_stageb_step2000.pt,0.75}"

TOP_K="${TOP_K:-100}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SPARSE_SEARCH_BATCH_SIZE="${SPARSE_SEARCH_BATCH_SIZE:-256}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-64}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-96}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-64}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
BM25_SAE_FUSION_MODE="${BM25_SAE_FUSION_MODE:-additive}"
SPARSE_DOT_IDF_MODE="${SPARSE_DOT_IDF_MODE:-none}"
SPARSE_DOT_IDF_GAMMA="${SPARSE_DOT_IDF_GAMMA:-0.0}"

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

echo "==== ${SWEEP_LABEL} start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "corpus_base=${CORPUS_BASE}"
echo "datasets=${DATASETS}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "qk=${QUERY_ACTIVE_K} dk=${DOC_ACTIVE_K}"
echo "encode_qk=${ENCODE_QUERY_FEATURE_K} encode_dk=${ENCODE_DOC_FEATURE_K}"
echo "max_df_ratio=${MAX_DF_RATIO}"
echo "fusion_mode=${BM25_SAE_FUSION_MODE}"
echo "sparse_dot_idf_mode=${SPARSE_DOT_IDF_MODE} gamma=${SPARSE_DOT_IDF_GAMMA}"
echo "log=${LOG_PATH}"

mkdir -p "${OUTPUT_DIR}/_bm25_cache"

run_one() {
  local label="\$1"
  local checkpoint="\$2"
  local bm25_weight="\$3"
  local dataset="\$4"
  local corpus_root="${CORPUS_BASE}/\${dataset}"
  local work_root="${OUTPUT_DIR}/\${label}/\${dataset}"
  local eval_json="\${work_root}/eval/m110_full_corpus_index_eval.json"
  local cache_dir="${OUTPUT_DIR}/_bm25_cache/\${dataset}"
  local container="${SESSION_NAME}_\${label}_\${dataset}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${eval_json}" ]]; then
    echo "== \$(date -Is) skip completed label=\${label} dataset=\${dataset} =="
    return
  fi

  echo "== \$(date -Is) start label=\${label} dataset=\${dataset} bm25=\${bm25_weight} =="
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
  --checkpoint '\${checkpoint}' \
  --output-dir '\${work_root}/eval' \
  --bm25-cache '\${cache_dir}/bm25_index_cache.pkl' \
  --score-fusion-sae-weight 1.0 \
  --score-fusion-bm25-weight '\${bm25_weight}' \
  --bm25-sae-fusion-mode '${BM25_SAE_FUSION_MODE}' \
  --bm25-sae-fixed-policy sparse_bm25:additive:'\${bm25_weight}':100 \
  --doc-active-k '${DOC_ACTIVE_K}' \
  --query-active-k '${QUERY_ACTIVE_K}' \
  --encode-doc-feature-k '${ENCODE_DOC_FEATURE_K}' \
  --encode-query-feature-k '${ENCODE_QUERY_FEATURE_K}' \
  --max-df-ratio '${MAX_DF_RATIO}' \
  --sparse-dot-idf-mode '${SPARSE_DOT_IDF_MODE}' \
  --sparse-dot-idf-gamma '${SPARSE_DOT_IDF_GAMMA}' \
  --top-k '${TOP_K}' \
  --doc-batch-size '${DOC_BATCH_SIZE}' \
  --query-batch-size '${QUERY_BATCH_SIZE}' \
  --sparse-search-batch-size '${SPARSE_SEARCH_BATCH_SIZE}' \
  --device '${DEVICE}' \
  \${rankings_arg}
"
  echo "== \$(date -Is) done label=\${label} dataset=\${dataset} =="
}

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint bm25_weight <<<"\${spec}"
  for dataset in ${DATASETS}; do
    run_one "\${label}" "\${checkpoint}" "\${bm25_weight}" "\${dataset}"
  done
done

python3 - <<'PY'
import json
from pathlib import Path

root = Path("${OUTPUT_DIR}")
specs = []
for raw in "${CHECKPOINT_SPECS}".split():
    label, checkpoint, bm25_weight = raw.split(",")
    specs.append((label, checkpoint, float(bm25_weight)))
datasets = "${DATASETS}".split()
metric_names = ["mrr@20", "ndcg@10", "recall@100", "map@100"]
metric_key = "bm25_sae_policy_sparse_bm25"
rows = []
for label, checkpoint, bm25_weight in specs:
    for dataset in datasets:
        path = root / label / dataset / "eval" / "m110_full_corpus_index_eval.json"
        if not path.exists():
            rows.append({
                "label": label,
                "dataset": dataset,
                "status": "missing",
                "checkpoint": checkpoint,
                "bm25_weight": bm25_weight,
                "path": str(path),
            })
            continue
        payload = json.loads(path.read_text())
        metrics = payload["metrics"]
        rows.append({
            "label": label,
            "dataset": dataset,
            "status": "ok",
            "checkpoint": checkpoint,
            "bm25_weight": bm25_weight,
            "path": str(path),
            "documents": payload["data"]["documents_with_embeddings"],
            "queries": payload["data"]["queries_with_embedding_and_relevance"],
            "bm25_sae_policy_sparse_bm25": metrics.get(metric_key),
            "bm25_sae_score_fusion": metrics.get("bm25_sae_score_fusion"),
            "sae": metrics.get("sae"),
            "bm25": metrics.get("bm25"),
            "dense": metrics.get("dense"),
            "diagnostics": payload["diagnostics"],
        })

macro = {}
for label, _checkpoint, _bm25_weight in specs:
    label_rows = [
        row for row in rows
        if row.get("label") == label and row.get("status") == "ok"
    ]
    agg = {}
    for metric in metric_names:
        values = [
            row["bm25_sae_policy_sparse_bm25"][metric]
            for row in label_rows
            if row.get("bm25_sae_policy_sparse_bm25")
            and metric in row["bm25_sae_policy_sparse_bm25"]
        ]
        if values:
            agg[metric] = sum(values) / len(values)
    macro[label] = agg

summary = {
    "notes": [
        "Official sparse sweep scores sparse_dot + BM25 only; latent_m310 is not included.",
        "BM25 weights follow each B1 training profile.",
        "SPARSE_DOT_IDF_MODE=${SPARSE_DOT_IDF_MODE}; SPARSE_DOT_IDF_GAMMA=${SPARSE_DOT_IDF_GAMMA}.",
        "MAX_DF_RATIO keeps historical official/M311 smoke cap for comparability.",
    ],
    "macro_bm25_sae_policy_sparse_bm25": macro,
    "rows": rows,
}
(root / "${SUMMARY_FILENAME}").write_text(
    json.dumps(summary, indent=2, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "==== ${SWEEP_LABEL} done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
