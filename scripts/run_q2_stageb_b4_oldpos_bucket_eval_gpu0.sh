#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B4 oldpos bucket checkpoint eval on GPU0.
#
# Evaluates selected B2 checkpoints on the A2 old-positive injection root as a
# diagnostic bucket only. This is not a training launcher.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b4-b2-oldpos-bucket-eval-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"

B2_RUN="${B2_RUN:-ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1}"
OLDPOS_ROOT="${OLDPOS_ROOT:-${RUNS_ROOT}/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2}"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-b2_step6000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step6000.pt b2_step7000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step7000.pt b2_step8000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step8000.pt b2_step9000,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step9000.pt b2_best_step8750,${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_best.pt}"

CANDIDATE_K="${CANDIDATE_K:-160}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-64}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
DEVICE="${DEVICE:-cuda}"
MATMUL_PRECISION="${MATMUL_PRECISION:-high}"
FORCE="${FORCE:-0}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_q2_eval_checkpoint_groups.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py" \
  "${OLDPOS_ROOT}/candidate_rows.jsonl" \
  "${OLDPOS_ROOT}/queries.jsonl" \
  "${OLDPOS_ROOT}/quality_qrels.json"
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

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q2 Stage-B B4 oldpos bucket eval start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "oldpos_root=${OLDPOS_ROOT}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "qk=${QUERY_ACTIVE_K} dk=${DOC_ACTIVE_K}"
echo "log=${LOG_PATH}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

mkdir -p "${OUTPUT_DIR}"

run_one() {
  local label="\$1"
  local checkpoint="\$2"
  local out_json="${OUTPUT_DIR}/\${label}/q2_oldpos_bucket_eval.json"
  local container="${SESSION_NAME}_\${label}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${out_json}" ]]; then
    echo "== \$(date -Is) skip completed label=\${label} =="
    return
  fi

  echo "== \$(date -Is) start label=\${label} checkpoint=\${checkpoint} =="
  mkdir -p "${OUTPUT_DIR}/\${label}"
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
python3 scripts/research_sae_q2_eval_checkpoint_groups.py \
  --candidate-root '${OLDPOS_ROOT}' \
  --checkpoint '\${checkpoint}' \
  --output '\${out_json}' \
  --candidate-k '${CANDIDATE_K}' \
  --eval-batch-size '${EVAL_BATCH_SIZE}' \
  --device '${DEVICE}' \
  --matmul-precision '${MATMUL_PRECISION}' \
  --indexed-doc-bank \
  --include-substring oldpos_injected \
  --include-substring q2_a2_oldpos_injection \
  --profile-name 'b4_oldpos_bucket_q64d96_m310profile' \
  --override-m310-latent-weight 1.0 \
  --override-m310-sparse-dot-weight 1.0 \
  --override-score-fusion-sae-weight 1.0 \
  --override-score-fusion-bm25-weight 0.75
"
  echo "== \$(date -Is) done label=\${label} =="
}

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint <<<"\${spec}"
  run_one "\${label}" "\${checkpoint}"
done

python3 - <<'PY'
import json
from pathlib import Path

root = Path("${OUTPUT_DIR}")
specs = []
for raw in "${CHECKPOINT_SPECS}".split():
    label, checkpoint = raw.split(",", 1)
    specs.append((label, checkpoint))

rows = []
for label, checkpoint in specs:
    path = root / label / "q2_oldpos_bucket_eval.json"
    if not path.exists():
        rows.append({
            "label": label,
            "checkpoint": checkpoint,
            "status": "missing",
            "path": str(path),
        })
        continue
    payload = json.loads(path.read_text())
    groups = payload.get("groups") or {}
    rows.append({
        "label": label,
        "checkpoint": checkpoint,
        "status": "ok",
        "path": str(path),
        "score_fusion_sae_weight": payload.get("score_fusion_sae_weight"),
        "score_fusion_bm25_weight": payload.get("score_fusion_bm25_weight"),
        "query_feature_k": payload.get("query_feature_k"),
        "doc_feature_k": payload.get("doc_feature_k"),
        "groups": {
            name: {
                "rows": metrics.get("rows"),
                "bm25_sae_mrr20": (metrics.get("bm25_sae_model") or {}).get("mrr@20"),
                "bm25_sae_hit20": (metrics.get("bm25_sae_model") or {}).get("hit@20"),
                "sae_mrr20": (metrics.get("sae_model") or {}).get("mrr@20"),
                "sae_hit20": (metrics.get("sae_model") or {}).get("hit@20"),
                "bm25_mrr20": (metrics.get("bm25") or {}).get("mrr@20"),
                "bm25_hit20": (metrics.get("bm25") or {}).get("hit@20"),
                "dense_mrr20": (metrics.get("dense") or {}).get("mrr@20"),
                "dense_hit20": (metrics.get("dense") or {}).get("hit@20"),
            }
            for name, metrics in groups.items()
        },
    })

summary = {
    "run_name": "${RUN_NAME}",
    "oldpos_root": "${OLDPOS_ROOT}",
    "notes": [
        "Diagnostic candidate-row bucket eval only.",
        "Includes all group plus groups matching oldpos_injected or q2_a2_oldpos_injection.",
        "Uses B-m310 profile: latent=1.0 sparse_dot=1.0 BM25=0.75.",
    ],
    "rows": rows,
}
(root / "q2_oldpos_bucket_eval_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "==== Q2 Stage-B B4 oldpos bucket eval done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
