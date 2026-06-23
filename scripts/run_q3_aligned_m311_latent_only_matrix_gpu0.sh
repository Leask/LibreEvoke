#!/usr/bin/env bash
set -Eeuo pipefail

# Aligned Q3/Q2/simple_c6 latent-only M311 matrix on GPU0.
#
# Eval-only: reads checkpoints and official corpus roots, writes reports, and
# does not mutate training outputs.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${REMOTE_ROOT}/q2_stagea_simplea13_lt_work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q3-aligned-m311-latent-only-matrix-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
OUTPUT_BASE="${OUTPUT_BASE:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
PROFILES="${PROFILES:-q64d96,64,96 q96d96,96,96}"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-simple_c6,${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt b2_recall020,${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-v1/bm25sae_stageb_best.pt q2_b5_step1500,${RUNS_ROOT}/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt q2_b2_step6000,${RUNS_ROOT}/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt q2_b5_step2500,${RUNS_ROOT}/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt q3_b5_step1500_s500,${RUNS_ROOT}/ii42-q3-sae-short-cont-lr1e6-q64d96-v1/b5_step1500/bm25sae_stageb_step500.pt q3_b2_step6000_s500,${RUNS_ROOT}/ii42-q3-sae-short-cont-lr1e6-q64d96-v1/b2_step6000/bm25sae_stageb_step500.pt q3_b5_step2500_s500,${RUNS_ROOT}/ii42-q3-sae-short-cont-lr1e6-q64d96-v1/b5_step2500/bm25sae_stageb_step500.pt}"

TOP_K="${TOP_K:-100}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
FORCE="${FORCE:-0}"
WRITE_RANKINGS="${WRITE_RANKINGS:-0}"

LATENT_BM25_K1="${LATENT_BM25_K1:-1.2}"
LATENT_BM25_B="${LATENT_BM25_B:-0.0}"
LATENT_BM25_IDF_GAMMA="${LATENT_BM25_IDF_GAMMA:-1.0}"
LATENT_BM25_TF_TRANSFORM="${LATENT_BM25_TF_TRANSFORM:-binary}"
LATENT_BM25_QUERY_TRANSFORM="${LATENT_BM25_QUERY_TRANSFORM:-raw}"
LATENT_BM25_LENGTH_MODE="${LATENT_BM25_LENGTH_MODE:-l0}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}" "${OUTPUT_BASE}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_m311_latent_only_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_m311_full_corpus_latent_bm25_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_common.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint <<<"${spec}"
  if [[ -z "${label}" || -z "${checkpoint}" || ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint in CHECKPOINT_SPECS entry: ${spec}" >&2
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

echo "==== aligned M311 latent-only matrix start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_base=${OUTPUT_BASE}"
echo "corpus_base=${CORPUS_BASE}"
echo "datasets=${DATASETS}"
echo "profiles=${PROFILES}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "latent_bm25=${LATENT_BM25_TF_TRANSFORM}/${LATENT_BM25_QUERY_TRANSFORM}/${LATENT_BM25_LENGTH_MODE}/b${LATENT_BM25_B}"
echo "max_df_ratio=${MAX_DF_RATIO} top_k=${TOP_K}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log=${LOG_PATH}"

mkdir -p "${OUTPUT_BASE}"

python3 - <<'PY'
import json
from pathlib import Path

payload = {
    "schema_version": 1,
    "manifest_type": "q3_aligned_m311_latent_only_matrix_v1",
    "created_by": "scripts/run_q3_aligned_m311_latent_only_matrix_gpu0.sh",
    "run_name": "${RUN_NAME}",
    "output_base": "${OUTPUT_BASE}",
    "metric_source": "latent_bm25",
    "checkpoints": [
        {"label": item.split(",", 1)[0], "checkpoint": item.split(",", 1)[1]}
        for item in "${CHECKPOINT_SPECS}".split()
    ],
    "datasets": "${DATASETS}".split(),
    "profiles": [
        {"name": raw.split(",")[0], "query_active_k": int(raw.split(",")[1]), "doc_active_k": int(raw.split(",")[2])}
        for raw in "${PROFILES}".split()
    ],
    "latent_bm25": {
        "k1": float("${LATENT_BM25_K1}"),
        "b": float("${LATENT_BM25_B}"),
        "idf_gamma": float("${LATENT_BM25_IDF_GAMMA}"),
        "tf_transform": "${LATENT_BM25_TF_TRANSFORM}",
        "query_transform": "${LATENT_BM25_QUERY_TRANSFORM}",
        "length_mode": "${LATENT_BM25_LENGTH_MODE}",
        "max_df_ratio": float("${MAX_DF_RATIO}"),
    },
    "gpu_policy": "GPU0 only",
}
path = Path("${OUTPUT_BASE}") / "q3_aligned_m311_latent_only_manifest_v1.json"
path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
print(f"wrote manifest {path}")
PY

run_one() {
  local profile_name="\$1"
  local query_k="\$2"
  local doc_k="\$3"
  local label="\$4"
  local checkpoint="\$5"
  local dataset="\$6"
  local output_dir="${OUTPUT_BASE}/\${profile_name}/\${label}/\${dataset}/eval"
  local eval_json="\${output_dir}/m311_full_corpus_latent_bm25_eval.json"
  local container="${SESSION_NAME}_\${profile_name}_\${label}_\${dataset}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${eval_json}" ]]; then
    echo "== \$(date -Is) skip completed profile=\${profile_name} label=\${label} dataset=\${dataset} =="
    return
  fi

  echo "== \$(date -Is) start profile=\${profile_name} label=\${label} dataset=\${dataset} checkpoint=\${checkpoint} =="
  mkdir -p "\${output_dir}"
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
    python3 scripts/research_sae_m311_latent_only_eval.py \
      --corpus-root "${CORPUS_BASE}/\${dataset}" \
      --checkpoint "\${checkpoint}" \
      --checkpoint-label "\${label}" \
      --dataset "\${dataset}" \
      --profile-name "\${profile_name}" \
      --output-dir "\${output_dir}" \
      --top-k "${TOP_K}" \
      --doc-batch-size "${DOC_BATCH_SIZE}" \
      --query-batch-size "${QUERY_BATCH_SIZE}" \
      --doc-active-k "\${doc_k}" \
      --query-active-k "\${query_k}" \
      --encode-doc-feature-k "\${doc_k}" \
      --encode-query-feature-k "\${query_k}" \
      --max-df-ratio "${MAX_DF_RATIO}" \
      --latent-bm25-k1 "${LATENT_BM25_K1}" \
      --latent-bm25-b "${LATENT_BM25_B}" \
      --latent-bm25-idf-gamma "${LATENT_BM25_IDF_GAMMA}" \
      --latent-bm25-tf-transform "${LATENT_BM25_TF_TRANSFORM}" \
      --latent-bm25-query-transform "${LATENT_BM25_QUERY_TRANSFORM}" \
      --latent-bm25-length-mode "${LATENT_BM25_LENGTH_MODE}" \
      --device cuda \
      \${rankings_arg}
  echo "== \$(date -Is) done profile=\${profile_name} label=\${label} dataset=\${dataset} =="
}

for profile in ${PROFILES}; do
  IFS=',' read -r profile_name query_k doc_k <<<"\${profile}"
  for spec in ${CHECKPOINT_SPECS}; do
    IFS=',' read -r label checkpoint <<<"\${spec}"
    for dataset in ${DATASETS}; do
      run_one "\${profile_name}" "\${query_k}" "\${doc_k}" "\${label}" "\${checkpoint}" "\${dataset}"
    done
  done
done

python3 - <<'PY'
import json
from pathlib import Path
from statistics import mean

root = Path("${OUTPUT_BASE}")
metrics = ("recall@100", "mrr@20", "ndcg@10", "map@100")
diag_fields = ("postings_touched", "accumulator_entries", "elapsed_sec")
rows = []
for path in sorted(root.glob("*/*/*/eval/m311_full_corpus_latent_bm25_eval.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    metric = payload["metrics"]["latent_bm25"]
    diag = payload["diagnostics"]["latent_bm25"]
    rows.append({
        "profile": payload.get("profile_name", path.parts[-5]),
        "label": payload.get("checkpoint_label", path.parts[-4]),
        "dataset": payload.get("dataset", path.parts[-3]),
        **{name: float(metric.get(name, 0.0)) for name in metrics},
        **{f"latent_{name}": float(diag.get(name, 0.0)) for name in diag_fields},
        "latent_atoms": int(payload["diagnostics"]["latent_index"].get("atoms", 0)),
        "latent_postings": int(payload["diagnostics"]["latent_index"].get("postings", 0)),
        "elapsed_seconds": float(payload.get("elapsed_seconds", 0.0)),
    })

macro_rows = []
for profile in sorted({row["profile"] for row in rows}):
    for label in sorted({row["label"] for row in rows if row["profile"] == profile}):
        selected = [row for row in rows if row["profile"] == profile and row["label"] == label]
        if not selected:
            continue
        macro_rows.append({
            "profile": profile,
            "label": label,
            "dataset": "macro",
            **{name: mean(row[name] for row in selected) for name in metrics},
            **{f"latent_{name}": mean(row[f"latent_{name}"] for row in selected) for name in diag_fields},
            "latent_atoms": mean(row["latent_atoms"] for row in selected),
            "latent_postings": mean(row["latent_postings"] for row in selected),
            "elapsed_seconds": sum(row["elapsed_seconds"] for row in selected),
        })

columns = [
    "profile",
    "label",
    "dataset",
    *metrics,
    *(f"latent_{name}" for name in diag_fields),
    "latent_atoms",
    "latent_postings",
    "elapsed_seconds",
]
out_tsv = root / "q3_aligned_m311_latent_only_matrix.tsv"
with out_tsv.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(columns) + "\n")
    for row in [*rows, *macro_rows]:
        handle.write("\t".join(str(row.get(column, "")) for column in columns) + "\n")

summary = {
    "rows": rows,
    "macro": macro_rows,
    "metrics": list(metrics),
}
out_json = root / "q3_aligned_m311_latent_only_matrix_summary.json"
out_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
print(f"wrote aggregate {out_tsv} rows={len(rows)} macro_rows={len(macro_rows)}")
print(f"wrote summary {out_json}")
PY

echo "==== aligned M311 latent-only matrix done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"
PID="$(tmux list-panes -t "${SESSION_NAME}" -F '#{pane_pid}' | head -n 1)"
echo "started tmux session=${SESSION_NAME} pid=${PID} log=${LOG_PATH} output_base=${OUTPUT_BASE}"
