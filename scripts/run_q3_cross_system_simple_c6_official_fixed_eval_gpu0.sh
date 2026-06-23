#!/usr/bin/env bash
set -Eeuo pipefail

# Fixed BM25+SAE full-corpus eval for simple_c6-family checkpoints on the
# M310B official scifact/nfcorpus/fiqa roots. This is eval-only.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q3-cross-system-simple-c6-official-fixed-eval-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"

CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-simple_c6,${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt b2_recall020,${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-v1/bm25sae_stageb_best.pt}"
OFFICIAL_ROOT_BASE="${OFFICIAL_ROOT_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
ROOT_SPECS="${ROOT_SPECS:-scifact,${OFFICIAL_ROOT_BASE}/scifact nfcorpus,${OFFICIAL_ROOT_BASE}/nfcorpus fiqa,${OFFICIAL_ROOT_BASE}/fiqa}"

TOP_K="${TOP_K:-100}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SPARSE_SEARCH_BATCH_SIZE="${SPARSE_SEARCH_BATCH_SIZE:-256}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
SCORE_FUSION_SAE_WEIGHT="${SCORE_FUSION_SAE_WEIGHT:-1.0}"
SCORE_FUSION_BM25_WEIGHT="${SCORE_FUSION_BM25_WEIGHT:-0.45}"
BM25_SAE_FUSION_MODE="${BM25_SAE_FUSION_MODE:-checkpoint}"
DEVICE="${DEVICE:-cuda}"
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

for spec in ${ROOT_SPECS}; do
  IFS=',' read -r label root <<<"${spec}"
  if [[ -z "${label}" || -z "${root}" ]]; then
    echo "bad ROOT_SPECS entry: ${spec}" >&2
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

echo "==== Q3 cross-system simple_c6 official fixed eval start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "root_specs=${ROOT_SPECS}"
echo "qk=${QUERY_ACTIVE_K} dk=${DOC_ACTIVE_K}"
echo "fusion_sae=${SCORE_FUSION_SAE_WEIGHT} fusion_bm25=${SCORE_FUSION_BM25_WEIGHT} mode=${BM25_SAE_FUSION_MODE}"
echo "log=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "${OUTPUT_DIR}/_bm25_cache"

safe_name() {
  printf '%s' "\$1" | tr -c 'A-Za-z0-9_' '_'
}

run_one() {
  local checkpoint_label="\$1"
  local checkpoint="\$2"
  local root_label="\$3"
  local root_path="\$4"
  local out_dir="${OUTPUT_DIR}/\${checkpoint_label}/\${root_label}"
  local eval_json="\${out_dir}/m110_full_corpus_index_eval.json"
  local cache="${OUTPUT_DIR}/_bm25_cache/\${root_label}.pkl"
  local container="${SESSION_NAME}_\${checkpoint_label}_\${root_label}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${eval_json}" ]]; then
    echo "== \$(date -Is) skip completed checkpoint=\${checkpoint_label} root=\${root_label} =="
    return
  fi

  echo "== \$(date -Is) start checkpoint=\${checkpoint_label} root=\${root_label} =="
  mkdir -p "\${out_dir}" "\$(dirname "\${cache}")"
  docker rm -f "\${container}" >/dev/null 2>&1 || true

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
  --corpus-root '\${root_path}' \
  --checkpoint '\${checkpoint}' \
  --output-dir '\${out_dir}' \
  --write-rankings \
  --bm25-cache '\${cache}' \
  --score-fusion-sae-weight '${SCORE_FUSION_SAE_WEIGHT}' \
  --score-fusion-bm25-weight '${SCORE_FUSION_BM25_WEIGHT}' \
  --bm25-sae-fusion-mode '${BM25_SAE_FUSION_MODE}' \
  --doc-active-k '${DOC_ACTIVE_K}' \
  --query-active-k '${QUERY_ACTIVE_K}' \
  --max-df-ratio '${MAX_DF_RATIO}' \
  --top-k '${TOP_K}' \
  --doc-batch-size '${DOC_BATCH_SIZE}' \
  --query-batch-size '${QUERY_BATCH_SIZE}' \
  --sparse-search-batch-size '${SPARSE_SEARCH_BATCH_SIZE}' \
  --device '${DEVICE}'
"
  echo "== \$(date -Is) done checkpoint=\${checkpoint_label} root=\${root_label} =="
}

for checkpoint_spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r checkpoint_label checkpoint <<<"\${checkpoint_spec}"
  checkpoint_label="\$(safe_name "\${checkpoint_label}")"
  for root_spec in ${ROOT_SPECS}; do
    IFS=',' read -r root_label root_path <<<"\${root_spec}"
    root_label="\$(safe_name "\${root_label}")"
    run_one "\${checkpoint_label}" "\${checkpoint}" "\${root_label}" "\${root_path}"
  done
done

python3 - <<'PY'
import json
from pathlib import Path

root = Path("${OUTPUT_DIR}")
metric_names = ["recall@100", "mrr@20", "ndcg@10", "map@100"]
sources = ["bm25_sae_score_fusion", "sae", "bm25"]
rows = []
for path in sorted(root.glob("*/*/m110_full_corpus_index_eval.json")):
    payload = json.loads(path.read_text())
    metrics = payload.get("metrics") or {}
    row = {
        "checkpoint": path.parents[1].name,
        "dataset": path.parent.name,
        "path": str(path),
        "data": payload.get("data") or {},
        "diagnostics": payload.get("diagnostics") or {},
        "sources": {},
    }
    for source in sources:
        values = metrics.get(source) or {}
        row["sources"][source] = {
            name: values.get(name)
            for name in metric_names
        }
    rows.append(row)

macro = {}
for checkpoint in sorted({row["checkpoint"] for row in rows}):
    macro[checkpoint] = {}
    selected = [row for row in rows if row["checkpoint"] == checkpoint]
    for source in sources:
        macro[checkpoint][source] = {}
        for name in metric_names:
            vals = [
                row["sources"][source].get(name)
                for row in selected
                if row["sources"][source].get(name) is not None
            ]
            macro[checkpoint][source][name] = (
                sum(float(value) for value in vals) / len(vals)
                if vals else None
            )

summary = {
    "run_name": "${RUN_NAME}",
    "output_dir": "${OUTPUT_DIR}",
    "checkpoint_specs": "${CHECKPOINT_SPECS}",
    "root_specs": "${ROOT_SPECS}",
    "query_active_k": int("${QUERY_ACTIVE_K}"),
    "doc_active_k": int("${DOC_ACTIVE_K}"),
    "score_fusion_sae_weight": float("${SCORE_FUSION_SAE_WEIGHT}"),
    "score_fusion_bm25_weight": float("${SCORE_FUSION_BM25_WEIGHT}"),
    "bm25_sae_fusion_mode": "${BM25_SAE_FUSION_MODE}",
    "rows": rows,
    "macro": macro,
}
(root / "simple_c6_official_fixed_eval_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True),
    encoding="utf-8",
)

lines = [
    "# simple_c6 official fixed eval summary",
    "",
    f"run_name={summary['run_name']}",
    f"output_dir={summary['output_dir']}",
    "",
    "| checkpoint | source | R@100 | MRR@20 | NDCG@10 | MAP@100 |",
    "|---|---|---:|---:|---:|---:|",
]
for checkpoint in sorted(macro):
    for source in sources:
        values = macro[checkpoint][source]
        lines.append(
            "| {checkpoint} | {source} | {recall:.6f} | {mrr:.6f} | {ndcg:.6f} | {mapv:.6f} |".format(
                checkpoint=checkpoint,
                source=source,
                recall=values["recall@100"] or 0.0,
                mrr=values["mrr@20"] or 0.0,
                ndcg=values["ndcg@10"] or 0.0,
                mapv=values["map@100"] or 0.0,
            )
        )
(root / "simple_c6_official_fixed_eval_summary.md").write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8",
)
print(json.dumps({"summary": str(root / "simple_c6_official_fixed_eval_summary.json")}, sort_keys=True))
PY

echo "==== Q3 cross-system simple_c6 official fixed eval done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"
echo "session=${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "output_dir=${OUTPUT_DIR}"
