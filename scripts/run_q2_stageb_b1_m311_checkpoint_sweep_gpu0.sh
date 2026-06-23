#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B1 M311 full-corpus checkpoint sweep on GPU0.
#
# Evaluates selected B1 checkpoints with latent_m310 + BM25 approximation.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b1-m311-checkpoint-sweep-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
SWEEP_LABEL="${SWEEP_LABEL:-Q2 Stage-B B1 M311 checkpoint sweep}"
SUMMARY_FILENAME="${SUMMARY_FILENAME:-b1_m311_checkpoint_sweep_summary.json}"

CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"

B1_LOW_RUN="${B1_LOW_RUN:-ii42-q2-stageb-b1-low-a1-h160-clean-ce-q64d96-b2000-v1}"
B1_M310_RUN="${B1_M310_RUN:-ii42-q2-stageb-b1-m310-a1-h160-clean-ce-q64d96-b2000-v1}"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-b1_low_step250,${RUNS_ROOT}/${B1_LOW_RUN}/bm25sae_stageb_step250.pt,0.46 b1_low_step1000,${RUNS_ROOT}/${B1_LOW_RUN}/bm25sae_stageb_step1000.pt,0.46 b1_low_step2000,${RUNS_ROOT}/${B1_LOW_RUN}/bm25sae_stageb_step2000.pt,0.46 b1_m310_step250,${RUNS_ROOT}/${B1_M310_RUN}/bm25sae_stageb_step250.pt,0.75 b1_m310_step500,${RUNS_ROOT}/${B1_M310_RUN}/bm25sae_stageb_step500.pt,0.75 b1_m310_step1000,${RUNS_ROOT}/${B1_M310_RUN}/bm25sae_stageb_step1000.pt,0.75 b1_m310_step2000,${RUNS_ROOT}/${B1_M310_RUN}/bm25sae_stageb_step2000.pt,0.75}"

TOP_K="${TOP_K:-100}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-64}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-96}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-64}"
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
  "${REPO_ROOT}/scripts/research_sae_m311_full_corpus_latent_bm25_eval.py" \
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
echo "fusion_mode=${BM25_LATENT_FUSION_MODE}"
echo "log=${LOG_PATH}"

mkdir -p "${OUTPUT_DIR}/_bm25_cache"

run_one() {
  local label="\$1"
  local checkpoint="\$2"
  local bm25_weight="\$3"
  local dataset="\$4"
  local corpus_root="${CORPUS_BASE}/\${dataset}"
  local work_root="${OUTPUT_DIR}/\${label}/\${dataset}"
  local eval_json="\${work_root}/eval/m311_full_corpus_latent_bm25_eval.json"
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
  --checkpoint '\${checkpoint}' \
  --output-dir '\${work_root}/eval' \
  --bm25-cache '\${cache_dir}/bm25_index_cache.pkl' \
  --score-fusion-latent-weight 1.0 \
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
metric_key = "bm25_latent_bm25_score_fusion"
metric_names = ["mrr@20", "ndcg@10", "recall@100", "map@100"]
rows = []
for label, checkpoint, bm25_weight in specs:
    for dataset in datasets:
        path = root / label / dataset / "eval" / "m311_full_corpus_latent_bm25_eval.json"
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
            "bm25_latent_bm25_score_fusion": metrics.get(metric_key),
            "latent_bm25": metrics.get("latent_bm25"),
            "bm25": metrics.get("bm25"),
            "latent_index": payload["diagnostics"]["latent_index"],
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
            row["bm25_latent_bm25_score_fusion"][metric]
            for row in label_rows
            if row.get("bm25_latent_bm25_score_fusion")
            and metric in row["bm25_latent_bm25_score_fusion"]
        ]
        if values:
            agg[metric] = sum(values) / len(values)
    macro[label] = agg

summary = {
    "notes": [
        "M311 sweep scores latent_m310 + BM25 only; sparse_dot is not included.",
        "BM25 weights follow each B1 training profile.",
        "MAX_DF_RATIO keeps historical M311 smoke cap for comparability.",
    ],
    "macro_bm25_latent_bm25_score_fusion": macro,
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
