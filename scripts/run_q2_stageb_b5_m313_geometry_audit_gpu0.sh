#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B5 M313 geometry/cost audit on GPU0.
#
# Audits B5 continuation checkpoints plus the B2 step8000 baseline.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${REMOTE_ROOT}/q2_stagea_simplea13_lt_work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/q2_stagea_simplea13_lt_work/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b5-step8000-cont-m313-geometry-audit-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"

CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
A1_BASELINE="${A1_BASELINE:-${RUNS_ROOT}/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt}"
B2_RUN="${B2_RUN:-ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1}"
B5_RUN="${B5_RUN:-ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1}"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-b2_step8000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step8000.pt b5_step500,${RUNS_ROOT}/${B5_RUN}/bm25sae_stageb_step500.pt b5_step1000,${RUNS_ROOT}/${B5_RUN}/bm25sae_stageb_step1000.pt b5_step1500,${RUNS_ROOT}/${B5_RUN}/bm25sae_stageb_step1500.pt b5_step2000,${RUNS_ROOT}/${B5_RUN}/bm25sae_stageb_step2000.pt b5_step2500,${RUNS_ROOT}/${B5_RUN}/bm25sae_stageb_step2500.pt b5_step3000,${RUNS_ROOT}/${B5_RUN}/bm25sae_stageb_step3000.pt}"

DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-64}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
TOP_K="${TOP_K:-1000}"

LATENT_BM25_K1="${LATENT_BM25_K1:-1.2}"
LATENT_BM25_B="${LATENT_BM25_B:-0.0}"
LATENT_BM25_IDF_GAMMA="${LATENT_BM25_IDF_GAMMA:-1.0}"
LATENT_BM25_TF_TRANSFORM="${LATENT_BM25_TF_TRANSFORM:-binary}"
LATENT_BM25_QUERY_TRANSFORM="${LATENT_BM25_QUERY_TRANSFORM:-raw}"
LATENT_BM25_LENGTH_MODE="${LATENT_BM25_LENGTH_MODE:-l0}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_m313_rlt_geometry_audit.py" \
  "${DIFFSAE_ROOT}/src" \
  "${A1_BASELINE}"
do
  if [[ ! -e "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

for dataset in ${DATASETS}; do
  if [[ ! -d "${CORPUS_BASE}/${dataset}" ]]; then
    echo "missing corpus root: ${CORPUS_BASE}/${dataset}" >&2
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

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q2 Stage-B B5 M313 geometry audit start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "datasets=${DATASETS}"
echo "qk=${QUERY_ACTIVE_K} dk=${DOC_ACTIVE_K}"
echo "log=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "${OUTPUT_DIR}"

write_summary() {
  python3 - "\${1}" <<'PY'
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
specs = []
for raw in os.environ["CHECKPOINT_SPECS"].split():
    label, checkpoint = raw.split(",", 1)
    specs.append((label, checkpoint))

rows = []
for label, checkpoint in specs:
    path = root / label / "m313_geometry_audit.json"
    if not path.exists():
        rows.append({
            "label": label,
            "checkpoint": checkpoint,
            "status": "missing",
            "path": str(path),
            "macro": None,
            "per_dataset": None,
        })
        continue
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        rows.append({
            "label": label,
            "checkpoint": checkpoint,
            "status": f"error: {exc}",
            "path": str(path),
            "macro": None,
            "per_dataset": None,
        })
        continue
    rows.append({
        "label": label,
        "checkpoint": checkpoint,
        "status": "complete",
        "path": str(path),
        "macro": payload.get("macro"),
        "per_dataset": payload.get("per_dataset"),
    })

summary = {
    "run_name": os.environ["RUN_NAME"],
    "output_dir": str(root),
    "notes": ["B5 continuation geometry/cost audit; includes B2 step8000 baseline."],
    "rows": rows,
}
(root / "m313_geometry_audit_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\\n",
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY
}

export RUN_NAME="${RUN_NAME}"
export CHECKPOINT_SPECS="${CHECKPOINT_SPECS}"

run_one() {
  local label="\$1"
  local checkpoint="\$2"
  local out_json="${OUTPUT_DIR}/\${label}/m313_geometry_audit.json"
  local out_md="${OUTPUT_DIR}/\${label}/m313_geometry_audit.md"
  local container="${SESSION_NAME}_\${label}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ -s "\${out_json}" ]]; then
    echo "== \$(date -Is) skip existing label=\${label} =="
    write_summary "${OUTPUT_DIR}"
    return
  fi

  echo "== \$(date -Is) start label=\${label} checkpoint=\${checkpoint} =="
  mkdir -p "${OUTPUT_DIR}/\${label}"
  docker rm -f "\${container}" >/dev/null 2>&1 || true

  docker run --rm \
    --name "\${container}" \
    --gpus device=0 \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e PYTHONPATH=/workspace/scripts:/diffsae-codex/src \
    -v "${REPO_ROOT}":/workspace \
    -v "${DIFFSAE_ROOT}":/diffsae-codex \
    -v "${REMOTE_ROOT}":"${REMOTE_ROOT}" \
    -w /workspace \
    "${IMAGE}" \
    python scripts/research_sae_m313_rlt_geometry_audit.py \
      --checkpoint "\${checkpoint}" \
      --checkpoint-id "\${label}" \
      --lineage "Q2 Stage-B B5 geometry/cost audit" \
      --experiment-stage "Q2-B5" \
      --baseline-checkpoint "${A1_BASELINE}" \
      --output-json "\${out_json}" \
      --output-md "\${out_md}" \
      --device "${DEVICE}" \
      --query-active-k "${QUERY_ACTIVE_K}" \
      --doc-active-k "${DOC_ACTIVE_K}" \
      --max-df-ratio "${MAX_DF_RATIO}" \
      --top-k "${TOP_K}" \
      --latent-bm25-k1 "${LATENT_BM25_K1}" \
      --latent-bm25-b "${LATENT_BM25_B}" \
      --latent-bm25-idf-gamma "${LATENT_BM25_IDF_GAMMA}" \
      --latent-bm25-tf-transform "${LATENT_BM25_TF_TRANSFORM}" \
      --latent-bm25-query-transform "${LATENT_BM25_QUERY_TRANSFORM}" \
      --latent-bm25-length-mode "${LATENT_BM25_LENGTH_MODE}" \
      $(printf -- "--corpus-root %q " ${CORPUS_BASE}/scifact ${CORPUS_BASE}/nfcorpus ${CORPUS_BASE}/fiqa)
  echo "== \$(date -Is) done label=\${label} =="
  write_summary "${OUTPUT_DIR}"
}

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint <<<"\${spec}"
  run_one "\${label}" "\${checkpoint}"
done

write_summary "${OUTPUT_DIR}"
echo "==== Q2 Stage-B B5 M313 geometry audit done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
