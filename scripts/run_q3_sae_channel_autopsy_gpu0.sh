#!/usr/bin/env bash
set -Eeuo pipefail

# Q3.0 SAE channel autopsy on GPU0.
#
# This is diagnostic-only. It does not train, mutate checkpoints, or use old
# M310B as a teacher. Run it on the remote GPU host.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${REMOTE_ROOT}/q2_stagea_simplea13_lt_work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q3-sae-channel-autopsy-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
PROFILES="${PROFILES:-q64d96,64,96 q96d192,96,192}"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-b5_step1500,${RUNS_ROOT}/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt b2_step6000,${RUNS_ROOT}/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt b5_step2500,${RUNS_ROOT}/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt}"
OLD_M310B_REFERENCE="${OLD_M310B_REFERENCE:-${RUNS_ROOT}/ii42-m310b-cached-scaleup-v1/m310_official_full_matrix_report.json}"

TOP_K="${TOP_K:-100}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
MAX_DOCS="${MAX_DOCS:-0}"
MAX_QUERIES="${MAX_QUERIES:-0}"
WRITE_PER_QUERY="${WRITE_PER_QUERY:-1}"
FORCE="${FORCE:-0}"

LATENT_BM25_K1="${LATENT_BM25_K1:-1.2}"
LATENT_BM25_B="${LATENT_BM25_B:-0.0}"
LATENT_BM25_IDF_GAMMA="${LATENT_BM25_IDF_GAMMA:-1.0}"
LATENT_BM25_TF_TRANSFORM="${LATENT_BM25_TF_TRANSFORM:-binary}"
LATENT_BM25_QUERY_TRANSFORM="${LATENT_BM25_QUERY_TRANSFORM:-raw}"
LATENT_BM25_LENGTH_MODE="${LATENT_BM25_LENGTH_MODE:-l0}"
M310_LATENT_SCORE_WEIGHT="${M310_LATENT_SCORE_WEIGHT:-1.0}"
M310_SPARSE_DOT_WEIGHT="${M310_SPARSE_DOT_WEIGHT:-0.1}"
HIGH_DF_RATIO="${HIGH_DF_RATIO:-0.12}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}" "${OUTPUT_DIR}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_q3_channel_autopsy.py" \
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

echo "==== Q3 SAE channel autopsy start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "repo_root=${REPO_ROOT}"
echo "diffsae_root=${DIFFSAE_ROOT}"
echo "datasets=${DATASETS}"
echo "profiles=${PROFILES}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log=${LOG_PATH}"

mkdir -p "${OUTPUT_DIR}"

python3 - <<'PY'
import json
from pathlib import Path

payload = {
    "schema_version": 1,
    "manifest_type": "q3_eval_manifest_v1",
    "created_by": "scripts/run_q3_sae_channel_autopsy_gpu0.sh",
    "run_name": "${RUN_NAME}",
    "output_dir": "${OUTPUT_DIR}",
    "checkpoints": [
        {"label": item.split(",", 1)[0], "checkpoint": item.split(",", 1)[1]}
        for item in "${CHECKPOINT_SPECS}".split()
    ],
    "old_m310b_reference": "${OLD_M310B_REFERENCE}",
    "datasets": "${DATASETS}".split(),
    "profiles": [
        {"name": raw.split(",")[0], "query_active_k": int(raw.split(",")[1]), "doc_active_k": int(raw.split(",")[2])}
        for raw in "${PROFILES}".split()
    ],
    "scorers": [
        "sparse_dot",
        "latent_bm25",
        "m310_latent_plus_sparse_dot",
    ],
    "latent_bm25": {
        "k1": float("${LATENT_BM25_K1}"),
        "b": float("${LATENT_BM25_B}"),
        "idf_gamma": float("${LATENT_BM25_IDF_GAMMA}"),
        "tf_transform": "${LATENT_BM25_TF_TRANSFORM}",
        "query_transform": "${LATENT_BM25_QUERY_TRANSFORM}",
        "length_mode": "${LATENT_BM25_LENGTH_MODE}",
    },
    "m310_plus_sparse": {
        "latent_weight": float("${M310_LATENT_SCORE_WEIGHT}"),
        "sparse_dot_weight": float("${M310_SPARSE_DOT_WEIGHT}"),
    },
    "gpu_policy": "GPU0 only",
}
path = Path("${OUTPUT_DIR}") / "q3_eval_manifest_v1.json"
path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
print(f"wrote manifest {path}")
PY

run_one() {
  local label="\$1"
  local checkpoint="\$2"
  local dataset="\$3"
  local profile_name="\$4"
  local query_k="\$5"
  local doc_k="\$6"
  local work_dir="${OUTPUT_DIR}/\${label}/\${dataset}/\${profile_name}"
  local output_json="\${work_dir}/q3_sae_channel_autopsy.json"
  local container="${SESSION_NAME}_\${label}_\${dataset}_\${profile_name}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${output_json}" ]]; then
    echo "== \$(date -Is) skip completed label=\${label} dataset=\${dataset} profile=\${profile_name} =="
    return
  fi

  echo "== \$(date -Is) start label=\${label} dataset=\${dataset} profile=\${profile_name} checkpoint=\${checkpoint} =="
  mkdir -p "\${work_dir}"
  docker rm -f "\${container}" >/dev/null 2>&1 || true

  local per_query_arg=
  if [[ "${WRITE_PER_QUERY}" == "1" ]]; then
    per_query_arg=--write-per-query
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
    python3 scripts/research_sae_q3_channel_autopsy.py \
      --corpus-root "${CORPUS_BASE}/\${dataset}" \
      --checkpoint "\${checkpoint}" \
      --checkpoint-label "\${label}" \
      --dataset "\${dataset}" \
      --profile-name "\${profile_name}" \
      --output-dir "\${work_dir}" \
      --top-k "${TOP_K}" \
      --doc-batch-size "${DOC_BATCH_SIZE}" \
      --query-batch-size "${QUERY_BATCH_SIZE}" \
      --doc-active-k "\${doc_k}" \
      --query-active-k "\${query_k}" \
      --encode-doc-feature-k "\${doc_k}" \
      --encode-query-feature-k "\${query_k}" \
      --max-docs "${MAX_DOCS}" \
      --max-queries "${MAX_QUERIES}" \
      --latent-bm25-k1 "${LATENT_BM25_K1}" \
      --latent-bm25-b "${LATENT_BM25_B}" \
      --latent-bm25-idf-gamma "${LATENT_BM25_IDF_GAMMA}" \
      --latent-bm25-tf-transform "${LATENT_BM25_TF_TRANSFORM}" \
      --latent-bm25-query-transform "${LATENT_BM25_QUERY_TRANSFORM}" \
      --latent-bm25-length-mode "${LATENT_BM25_LENGTH_MODE}" \
      --m310-latent-score-weight "${M310_LATENT_SCORE_WEIGHT}" \
      --m310-sparse-dot-weight "${M310_SPARSE_DOT_WEIGHT}" \
      --high-df-ratio "${HIGH_DF_RATIO}" \
      \${per_query_arg}
  echo "== \$(date -Is) done label=\${label} dataset=\${dataset} profile=\${profile_name} =="
}

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint <<<"\${spec}"
  for dataset in ${DATASETS}; do
    for profile in ${PROFILES}; do
      IFS=',' read -r profile_name query_k doc_k <<<"\${profile}"
      run_one "\${label}" "\${checkpoint}" "\${dataset}" "\${profile_name}" "\${query_k}" "\${doc_k}"
    done
  done
done

python3 - <<'PY'
from pathlib import Path

root = Path("${OUTPUT_DIR}")
out = root / "q3_sae_channel_autopsy_v1.tsv"
header = None
rows = []
for path in sorted(root.glob("*/*/*/q3_sae_channel_autopsy.tsv")):
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        continue
    if header is None:
        header = lines[0]
    for line in lines[1:]:
        if line:
            rows.append(line)
if header is not None:
    out.write_text("\\n".join([header, *rows]) + "\\n", encoding="utf-8")
    print(f"wrote aggregate {out} rows={len(rows)}")
else:
    print("no TSV rows found")
PY

echo "==== Q3 SAE channel autopsy done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"
PID="$(tmux list-panes -t "${SESSION_NAME}" -F '#{pane_pid}' | head -n 1)"
echo "started tmux session=${SESSION_NAME} pid=${PID} log=${LOG_PATH} output_dir=${OUTPUT_DIR}"
