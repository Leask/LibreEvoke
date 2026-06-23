#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B4 TREC heldout qrels gate on GPU0.
#
# Evaluates selected B2 checkpoints on TREC DL 2020 g0/g01 heldout roots with
# Q2 B-m310 latent-BM25 settings. This is not a training launcher.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b4-b2-trec-qrels-gate-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"

B2_RUN="${B2_RUN:-ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1}"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-b2_step6000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step6000.pt b2_step7000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step7000.pt b2_step8000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step8000.pt b2_step9000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step9000.pt b2_best_step8750,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_best.pt}"

TREC_ROOT_BASE="${TREC_ROOT_BASE:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots}"
TREC_ROOT_SPECS="${TREC_ROOT_SPECS:-trec2020_g0,${TREC_ROOT_BASE}/trec_g0_ce_w1/eval trec2020_g01,${TREC_ROOT_BASE}/trec_g01_ce_w1/eval}"
BM25_WEIGHTS="${BM25_WEIGHTS:-0.75 0.46}"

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
  IFS=',' read -r label checkpoint <<<"${spec}"
  if [[ -z "${label}" || -z "${checkpoint}" ]]; then
    echo "bad CHECKPOINT_SPECS entry: ${spec}" >&2
    exit 1
  fi
  if [[ ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint for ${label}: ${checkpoint}" >&2
    exit 1
  fi
done

for spec in ${TREC_ROOT_SPECS}; do
  IFS=',' read -r label root <<<"${spec}"
  if [[ -z "${label}" || -z "${root}" ]]; then
    echo "bad TREC_ROOT_SPECS entry: ${spec}" >&2
    exit 1
  fi
  for name in documents.jsonl queries.jsonl quality_qrels.json; do
    if [[ ! -s "${root}/${name}" ]]; then
      echo "missing root input: ${root}/${name}" >&2
      exit 1
    fi
  done
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q2 Stage-B B4 TREC qrels gate start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "trec_root_specs=${TREC_ROOT_SPECS}"
echo "bm25_weights=${BM25_WEIGHTS}"
echo "qk=${QUERY_ACTIVE_K} dk=${DOC_ACTIVE_K}"
echo "encode_qk=${ENCODE_QUERY_FEATURE_K} encode_dk=${ENCODE_DOC_FEATURE_K}"
echo "log=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "${OUTPUT_DIR}/_bm25_cache"

safe_name() {
  printf '%s' "\$1" | tr -c 'A-Za-z0-9_' '_'
}

weight_name() {
  printf '%s' "\$1" | tr '.' 'p'
}

run_one() {
  local checkpoint_label="\$1"
  local checkpoint="\$2"
  local root_label="\$3"
  local root_path="\$4"
  local bm25_weight="\$5"
  local bm25_label
  bm25_label="\$(weight_name "\${bm25_weight}")"
  local out_dir="${OUTPUT_DIR}/\${checkpoint_label}/bm25w\${bm25_label}/\${root_label}"
  local eval_json="\${out_dir}/m311_full_corpus_latent_bm25_eval.json"
  local cache="${OUTPUT_DIR}/_bm25_cache/\${root_label}.pkl"
  local container="${SESSION_NAME}_\${checkpoint_label}_\${root_label}_\${bm25_label}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${eval_json}" ]]; then
    echo "== \$(date -Is) skip completed checkpoint=\${checkpoint_label} root=\${root_label} bm25=\${bm25_weight} =="
    return
  fi

  echo "== \$(date -Is) start checkpoint=\${checkpoint_label} root=\${root_label} bm25=\${bm25_weight} =="
  mkdir -p "\${out_dir}" "\$(dirname "\${cache}")"
  docker rm -f "\${container}" >/dev/null 2>&1 || true

  local skip_dense_arg=
  if [[ "${SKIP_DENSE}" == "1" ]]; then
    skip_dense_arg=--skip-dense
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
  --corpus-root '\${root_path}' \
  --checkpoint '\${checkpoint}' \
  --output-dir '\${out_dir}' \
  --bm25-cache '\${cache}' \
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
  \${skip_dense_arg}
"
  echo "== \$(date -Is) done checkpoint=\${checkpoint_label} root=\${root_label} bm25=\${bm25_weight} =="
}

for checkpoint_spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r checkpoint_label checkpoint <<<"\${checkpoint_spec}"
  checkpoint_label="\$(safe_name "\${checkpoint_label}")"
  for root_spec in ${TREC_ROOT_SPECS}; do
    IFS=',' read -r root_label root_path <<<"\${root_spec}"
    root_label="\$(safe_name "\${root_label}")"
    for bm25_weight in ${BM25_WEIGHTS}; do
      run_one "\${checkpoint_label}" "\${checkpoint}" "\${root_label}" "\${root_path}" "\${bm25_weight}"
    done
  done
done

python3 - <<'PY'
import json
from pathlib import Path

root = Path("${OUTPUT_DIR}")
metric_names = ["mrr@20", "ndcg@10", "recall@100", "map@100"]
rows = []
for path in sorted(root.glob("*/bm25w*/*/m311_full_corpus_latent_bm25_eval.json")):
    payload = json.loads(path.read_text())
    metrics = payload.get("metrics") or {}
    fused = metrics.get("bm25_latent_bm25_score_fusion") or {}
    latent = metrics.get("latent_bm25") or {}
    bm25 = metrics.get("bm25") or {}
    rows.append({
        "checkpoint": path.parents[2].name,
        "bm25_weight": float(path.parents[1].name.replace("bm25w", "").replace("p", ".")),
        "root": path.parent.name,
        "path": str(path),
        "queries": (payload.get("data") or {}).get("queries_with_embedding_and_relevance"),
        "documents": (payload.get("data") or {}).get("documents_with_embeddings"),
        "fused": {name: fused.get(name) for name in metric_names},
        "latent": {name: latent.get(name) for name in metric_names},
        "bm25": {name: bm25.get(name) for name in metric_names},
        "status": "ok",
    })
summary = {
    "run_name": "${RUN_NAME}",
    "notes": [
        "Q2 Stage-B B4 TREC heldout gate.",
        "Uses M311 latent_m310 + BM25, Q2 q64/d96 binary/raw/l0 settings.",
        "Roots are TREC 2020 g0/g01 heldout eval roots.",
    ],
    "rows": rows,
}
(root / "q2_stageb_b4_trec_qrels_gate_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "==== Q2 Stage-B B4 TREC qrels gate done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
