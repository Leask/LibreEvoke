#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B0 frozen M311 full-corpus latent profile smoke on GPU0.
#
# This wrapper intentionally evaluates only latent_m310 + BM25 surfaces because
# research_sae_m311_full_corpus_latent_bm25_eval.py does not score sparse_dot.
# Treat B-low/B-m310 rows here as latent+BM25 approximations, not exact
# Stage-B combined scorer profiles.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b0-a1-frozen-m311-latent-profiles-v1}"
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
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-64}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-96}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-64}"

# Keep the historical M311 smoke DF cap for comparability. Run a separate
# no-cap audit if we need to isolate the "no hard DF cap" scorer variant.
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"

LATENT_BM25_K1="${LATENT_BM25_K1:-1.2}"
LATENT_BM25_B="${LATENT_BM25_B:-0.0}"
LATENT_BM25_IDF_GAMMA="${LATENT_BM25_IDF_GAMMA:-1.0}"
LATENT_BM25_TF_TRANSFORM="${LATENT_BM25_TF_TRANSFORM:-binary}"
LATENT_BM25_QUERY_TRANSFORM="${LATENT_BM25_QUERY_TRANSFORM:-raw}"
LATENT_BM25_LENGTH_MODE="${LATENT_BM25_LENGTH_MODE:-l0}"
BM25_LATENT_FUSION_MODE="${BM25_LATENT_FUSION_MODE:-additive}"

DEVICE="${DEVICE:-cuda}"
SKIP_DENSE="${SKIP_DENSE:-1}"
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
  "${REPO_ROOT}/scripts/research_sae_m311_full_corpus_latent_bm25_eval.py" \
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

echo "==== Q2 Stage-B B0 M311 latent profile smoke start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "checkpoint=${A1_CHECKPOINT}"
echo "corpus_base=${CORPUS_BASE}"
echo "datasets=${DATASETS}"
echo "qk=${QUERY_ACTIVE_K} dk=${DOC_ACTIVE_K}"
echo "encode_qk=${ENCODE_QUERY_FEATURE_K} encode_dk=${ENCODE_DOC_FEATURE_K}"
echo "max_df_ratio=${MAX_DF_RATIO}"
echo "latent_tf=${LATENT_BM25_TF_TRANSFORM} query_transform=${LATENT_BM25_QUERY_TRANSFORM} length_mode=${LATENT_BM25_LENGTH_MODE} b=${LATENT_BM25_B}"
echo "fusion_mode=${BM25_LATENT_FUSION_MODE}"
echo "log=${LOG_PATH}"

mkdir -p "${OUTPUT_DIR}/_bm25_cache"

run_profile_dataset() {
  local profile="\$1"
  local latent_weight="\$2"
  local bm25_weight="\$3"
  local dataset="\$4"
  local corpus_root="${CORPUS_BASE}/\${dataset}"
  local work_root="${OUTPUT_DIR}/\${profile}/\${dataset}"
  local eval_json="\${work_root}/eval/m311_full_corpus_latent_bm25_eval.json"
  local cache_dir="${OUTPUT_DIR}/_bm25_cache/\${dataset}"
  local container="${SESSION_NAME}_\${profile}_\${dataset}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${eval_json}" ]]; then
    echo "== \$(date -Is) skip completed profile=\${profile} dataset=\${dataset} =="
    return
  fi

  echo "== \$(date -Is) start profile=\${profile} dataset=\${dataset} latent=\${latent_weight} bm25=\${bm25_weight} =="
  mkdir -p "\${work_root}/eval" "\${cache_dir}"
  docker rm -f "\${container}" >/dev/null 2>&1 || true

  local skip_dense_arg=
  if [[ "${SKIP_DENSE}" == "1" ]]; then
    skip_dense_arg=--skip-dense
  fi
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
python3 scripts/research_sae_m311_full_corpus_latent_bm25_eval.py \
  --corpus-root '\${corpus_root}' \
  --checkpoint '${A1_CHECKPOINT}' \
  --output-dir '\${work_root}/eval' \
  --bm25-cache '\${cache_dir}/bm25_index_cache.pkl' \
  --score-fusion-latent-weight '\${latent_weight}' \
  --score-fusion-bm25-weight '\${bm25_weight}' \
  --bm25-latent-fusion-mode '${BM25_LATENT_FUSION_MODE}' \
  --doc-active-k '${DOC_ACTIVE_K}' \
  --query-active-k '${QUERY_ACTIVE_K}' \
  --encode-doc-feature-k '${ENCODE_DOC_FEATURE_K}' \
  --encode-query-feature-k '${ENCODE_QUERY_FEATURE_K}' \
  --max-df-ratio '${MAX_DF_RATIO}' \
  --top-k '${TOP_K}' \
  --doc-batch-size '${DOC_BATCH_SIZE}' \
  --query-batch-size '${QUERY_BATCH_SIZE}' \
  --latent-bm25-k1 '${LATENT_BM25_K1}' \
  --latent-bm25-b '${LATENT_BM25_B}' \
  --latent-bm25-idf-gamma '${LATENT_BM25_IDF_GAMMA}' \
  --latent-bm25-tf-transform '${LATENT_BM25_TF_TRANSFORM}' \
  --latent-bm25-query-transform '${LATENT_BM25_QUERY_TRANSFORM}' \
  --latent-bm25-length-mode '${LATENT_BM25_LENGTH_MODE}' \
  --device '${DEVICE}' \
  \${skip_dense_arg} \${rankings_arg}
"
  echo "== \$(date -Is) done profile=\${profile} dataset=\${dataset} =="
}

for dataset in ${DATASETS}; do
  run_profile_dataset latent_only 1.0 0.000001 "\${dataset}"
  run_profile_dataset b_low_latent_bm25046 1.0 0.46 "\${dataset}"
  run_profile_dataset b_m310_latent_bm25075 1.0 0.75 "\${dataset}"
done

python3 - <<'PY'
import json
from pathlib import Path

root = Path("${OUTPUT_DIR}")
metric_key = "bm25_latent_bm25_score_fusion"
rows = []
profiles = [
    "latent_only",
    "b_low_latent_bm25046",
    "b_m310_latent_bm25075",
]
datasets = "${DATASETS}".split()
for profile in profiles:
    for dataset in datasets:
        path = root / profile / dataset / "eval" / "m311_full_corpus_latent_bm25_eval.json"
        if not path.exists():
            rows.append({
                "profile": profile,
                "dataset": dataset,
                "status": "missing",
                "path": str(path),
            })
            continue
        payload = json.loads(path.read_text())
        metrics = payload["metrics"]
        row = {
            "profile": profile,
            "dataset": dataset,
            "status": "ok",
            "path": str(path),
            "documents": payload["data"]["documents_with_embeddings"],
            "queries": payload["data"]["queries_with_embedding_and_relevance"],
            "latent_index": payload["diagnostics"]["latent_index"],
            "latent_bm25": metrics.get("latent_bm25"),
            "bm25": metrics.get("bm25"),
            "bm25_latent_bm25_score_fusion": metrics.get(metric_key),
            "bm25_latent_bm25_rrf": metrics.get("bm25_latent_bm25_rrf"),
        }
        rows.append(row)

macro = {}
metric_names = ["mrr@20", "ndcg@10", "recall@100", "map@100"]
for profile in profiles:
    profile_rows = [
        row for row in rows
        if row.get("profile") == profile and row.get("status") == "ok"
    ]
    if not profile_rows:
        continue
    agg = {}
    for metric in metric_names:
        values = [
            row["bm25_latent_bm25_score_fusion"][metric]
            for row in profile_rows
            if row.get("bm25_latent_bm25_score_fusion")
            and metric in row["bm25_latent_bm25_score_fusion"]
        ]
        if values:
            agg[metric] = sum(values) / len(values)
    macro[profile] = agg

summary = {
    "notes": [
        "M311 script scores latent_m310 + BM25 only; sparse_dot is not included.",
        "b_low_latent_bm25046 approximates B-low with sparse_dot omitted.",
        "b_m310_latent_bm25075 approximates B-m310 with sparse_dot omitted.",
        "MAX_DF_RATIO keeps historical M311 smoke cap for comparability.",
    ],
    "macro_bm25_latent_bm25_score_fusion": macro,
    "rows": rows,
}
(root / "b0_m311_latent_profile_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "==== Q2 Stage-B B0 M311 latent profile smoke done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
