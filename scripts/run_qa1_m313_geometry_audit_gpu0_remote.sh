#!/usr/bin/env bash
set -Eeuo pipefail

# Qa1 M313 geometry/cost audit on GPU0.
#
# Eval-only: this script does not train, mutate checkpoints, or modify remote
# branches. It audits saved-best Qa1 checkpoints on Qa candidate roots.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-qa1-m313-geometry-savedbest-heldout-q96d192-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

CORPUS_ROOTS="${CORPUS_ROOTS:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data/qa_heldout_fullcorpus_proxy_v2}"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-qa1_q128_savedbest,${RUNS_ROOT}/ii42-qa1-stagea-a1-wide-sparsedot-ce-q128d256-h160-b3000-v1/bm25sae_stagea_best.pt qa1_a2_savedbest,${RUNS_ROOT}/ii42-qa1-stagea-a2-multiactive-q96d192-q128d256-q64d96-h160-b3000-v1/bm25sae_stagea_best.pt}"
PROFILES="${PROFILES:-q96d192,96,192}"
BASELINE_CHECKPOINT="${BASELINE_CHECKPOINT:-}"

MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
TOP_K="${TOP_K:-1000}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
LATENT_BM25_K1="${LATENT_BM25_K1:-1.2}"
LATENT_BM25_B="${LATENT_BM25_B:-0.0}"
LATENT_BM25_IDF_GAMMA="${LATENT_BM25_IDF_GAMMA:-1.0}"
LATENT_BM25_TF_TRANSFORM="${LATENT_BM25_TF_TRANSFORM:-binary}"
LATENT_BM25_QUERY_TRANSFORM="${LATENT_BM25_QUERY_TRANSFORM:-raw}"
LATENT_BM25_LENGTH_MODE="${LATENT_BM25_LENGTH_MODE:-l0}"
DEVICE="${DEVICE:-cuda}"
FORCE="${FORCE:-0}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}" "${OUTPUT_DIR}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_m313_rlt_geometry_audit.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

if [[ -n "${BASELINE_CHECKPOINT}" && ! -s "${BASELINE_CHECKPOINT}" ]]; then
  echo "missing baseline checkpoint: ${BASELINE_CHECKPOINT}" >&2
  exit 1
fi

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint <<<"${spec}"
  if [[ -z "${label}" || -z "${checkpoint}" || ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint in CHECKPOINT_SPECS entry: ${spec}" >&2
    exit 1
  fi
done

for corpus_root in ${CORPUS_ROOTS}; do
  for required_file in documents.jsonl queries.jsonl quality_qrels.json; do
    if [[ ! -s "${corpus_root}/${required_file}" ]]; then
      echo "missing corpus input: ${corpus_root}/${required_file}" >&2
      exit 1
    fi
  done
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Qa1 M313 geometry audit start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "repo_root=${REPO_ROOT}"
echo "diffsae_root=${DIFFSAE_ROOT}"
echo "corpus_roots=${CORPUS_ROOTS}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "profiles=${PROFILES}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "${OUTPUT_DIR}"

write_manifest() {
  python3 - <<'PY'
from __future__ import annotations
import json
from pathlib import Path

payload = {
    "schema_version": 1,
    "manifest_type": "qa1_m313_geometry_audit_manifest_v1",
    "run_name": "${RUN_NAME}",
    "output_dir": "${OUTPUT_DIR}",
    "corpus_roots": "${CORPUS_ROOTS}".split(),
    "checkpoints": [
        {"label": item.split(",", 1)[0], "checkpoint": item.split(",", 1)[1]}
        for item in "${CHECKPOINT_SPECS}".split()
    ],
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
    },
    "baseline_checkpoint": "${BASELINE_CHECKPOINT}",
    "gpu_policy": "GPU0 only",
}
path = Path("${OUTPUT_DIR}") / "qa1_m313_geometry_audit_manifest_v1.json"
path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
print(f"wrote manifest {path}")
PY
}

write_summary() {
  python3 - <<'PY'
from __future__ import annotations
import json
from pathlib import Path

root = Path("${OUTPUT_DIR}")
rows = []
for spec in "${CHECKPOINT_SPECS}".split():
    label, checkpoint = spec.split(",", 1)
    for raw_profile in "${PROFILES}".split():
        profile = raw_profile.split(",", 1)[0]
        path = root / label / profile / "m313_geometry_audit.json"
        row = {
            "label": label,
            "checkpoint": checkpoint,
            "profile": profile,
            "path": str(path),
        }
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            row.update({
                "status": "complete",
                "macro": payload.get("macro"),
                "per_dataset": payload.get("per_dataset"),
            })
        else:
            row.update({"status": "missing", "macro": None, "per_dataset": None})
        rows.append(row)

summary = {
    "run_name": "${RUN_NAME}",
    "output_dir": "${OUTPUT_DIR}",
    "rows": rows,
}
path = root / "m313_geometry_audit_summary.json"
path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
print(json.dumps(summary, indent=2, sort_keys=True))
PY
}

run_one() {
  local label="\$1"
  local checkpoint="\$2"
  local profile_name="\$3"
  local query_k="\$4"
  local doc_k="\$5"
  local work_dir="${OUTPUT_DIR}/\${label}/\${profile_name}"
  local out_json="\${work_dir}/m313_geometry_audit.json"
  local out_md="\${work_dir}/m313_geometry_audit.md"
  local container="${SESSION_NAME}_\${label}_\${profile_name}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${out_json}" ]]; then
    echo "== \$(date -Is) skip completed label=\${label} profile=\${profile_name} =="
    write_summary
    return
  fi

  echo "== \$(date -Is) start label=\${label} profile=\${profile_name} checkpoint=\${checkpoint} =="
  mkdir -p "\${work_dir}"
  docker rm -f "\${container}" >/dev/null 2>&1 || true

  local corpus_args=()
  for corpus_root in ${CORPUS_ROOTS}; do
    corpus_args+=(--corpus-root "\${corpus_root}")
  done
  local baseline_args=()
  if [[ -n "${BASELINE_CHECKPOINT}" ]]; then
    baseline_args=(--baseline-checkpoint "${BASELINE_CHECKPOINT}")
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
    python3 scripts/research_sae_m313_rlt_geometry_audit.py \
      --checkpoint "\${checkpoint}" \
      --checkpoint-id "\${label}_\${profile_name}" \
      --lineage "Qa1 saved-best geometry audit" \
      --experiment-stage "Qa1" \
      "\${baseline_args[@]}" \
      "\${corpus_args[@]}" \
      --output-json "\${out_json}" \
      --output-md "\${out_md}" \
      --device "${DEVICE}" \
      --query-active-k "\${query_k}" \
      --doc-active-k "\${doc_k}" \
      --max-df-ratio "${MAX_DF_RATIO}" \
      --top-k "${TOP_K}" \
      --doc-batch-size "${DOC_BATCH_SIZE}" \
      --query-batch-size "${QUERY_BATCH_SIZE}" \
      --latent-bm25-k1 "${LATENT_BM25_K1}" \
      --latent-bm25-b "${LATENT_BM25_B}" \
      --latent-bm25-idf-gamma "${LATENT_BM25_IDF_GAMMA}" \
      --latent-bm25-tf-transform "${LATENT_BM25_TF_TRANSFORM}" \
      --latent-bm25-query-transform "${LATENT_BM25_QUERY_TRANSFORM}" \
      --latent-bm25-length-mode "${LATENT_BM25_LENGTH_MODE}"
  echo "== \$(date -Is) done label=\${label} profile=\${profile_name} =="
  write_summary
}

write_manifest

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint <<<"\${spec}"
  for raw_profile in ${PROFILES}; do
    IFS=',' read -r profile_name query_k doc_k <<<"\${raw_profile}"
    run_one "\${label}" "\${checkpoint}" "\${profile_name}" "\${query_k}" "\${doc_k}"
  done
done

write_summary
echo "==== Qa1 M313 geometry audit done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
