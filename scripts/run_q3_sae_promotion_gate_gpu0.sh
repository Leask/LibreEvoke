#!/usr/bin/env bash
set -Eeuo pipefail

# Q3 promotion gate on GPU0.
#
# Runs full-corpus SAE-only M311 latent-BM25 evaluation for scifact/nfcorpus/fiqa
# and aggregates Gate 1/2+ metrics. This is eval-only: it reads checkpoints and
# corpus roots, writes reports, and does not mutate training outputs.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${REMOTE_ROOT}/q2_stagea_simplea13_lt_work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

SHORT_CONT_BASE="${SHORT_CONT_BASE:-${RUNS_ROOT}/ii42-q3-sae-short-cont-lr1e6-q64d96-v1}"
RUN_NAME="${RUN_NAME:-ii42-q3-sae-promotion-gate-lr1e6-q64d96-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
OUTPUT_BASE="${OUTPUT_BASE:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"

CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-q2_b5_step1500,${RUNS_ROOT}/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step1500.pt q2_b2_step6000,${RUNS_ROOT}/ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1/bm25sae_stageb_step6000.pt q2_b5_step2500,${RUNS_ROOT}/ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/bm25sae_stageb_step2500.pt q3_b5_step1500_s250,${SHORT_CONT_BASE}/b5_step1500/bm25sae_stageb_step250.pt q3_b5_step1500_s500,${SHORT_CONT_BASE}/b5_step1500/bm25sae_stageb_step500.pt q3_b2_step6000_s250,${SHORT_CONT_BASE}/b2_step6000/bm25sae_stageb_step250.pt q3_b2_step6000_s500,${SHORT_CONT_BASE}/b2_step6000/bm25sae_stageb_step500.pt q3_b5_step2500_s250,${SHORT_CONT_BASE}/b5_step2500/bm25sae_stageb_step250.pt q3_b5_step2500_s500,${SHORT_CONT_BASE}/b5_step2500/bm25sae_stageb_step500.pt}"

TOP_K="${TOP_K:-100}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-64}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
FORCE="${FORCE:-0}"
WAIT_FOR_CHECKPOINTS="${WAIT_FOR_CHECKPOINTS:-0}"
WAIT_TIMEOUT_SECONDS="${WAIT_TIMEOUT_SECONDS:-43200}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-120}"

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
  "${REPO_ROOT}/scripts/research_sae_m311_full_corpus_latent_bm25_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_q3_gate_report.py" \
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
  if [[ -z "${label}" || -z "${checkpoint}" ]]; then
    echo "missing checkpoint in CHECKPOINT_SPECS entry: ${spec}" >&2
    exit 1
  fi
  if [[ ! -s "${checkpoint}" && "${WAIT_FOR_CHECKPOINTS}" != "1" ]]; then
    echo "missing checkpoint in CHECKPOINT_SPECS entry: ${spec}" >&2
    exit 1
  fi
  if [[ ! -s "${checkpoint}" ]]; then
    echo "will wait for checkpoint: ${checkpoint}" >&2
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

echo "==== Q3 SAE-only promotion gate start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_base=${OUTPUT_BASE}"
echo "corpus_base=${CORPUS_BASE}"
echo "datasets=${DATASETS}"
echo "checkpoint_specs=${CHECKPOINT_SPECS}"
echo "profile=q${QUERY_FEATURE_K}/d${DOC_FEATURE_K} top_k=${TOP_K} max_df_ratio=${MAX_DF_RATIO}"
echo "latent_bm25=${LATENT_BM25_TF_TRANSFORM}/${LATENT_BM25_QUERY_TRANSFORM}/${LATENT_BM25_LENGTH_MODE}/b${LATENT_BM25_B}"
echo "wait_for_checkpoints=${WAIT_FOR_CHECKPOINTS} wait_timeout_seconds=${WAIT_TIMEOUT_SECONDS} wait_poll_seconds=${WAIT_POLL_SECONDS}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log=${LOG_PATH}"

mkdir -p "${OUTPUT_BASE}"

wait_for_checkpoints() {
  if [[ "${WAIT_FOR_CHECKPOINTS}" != "1" ]]; then
    return
  fi
  local started
  started="\$(date +%s)"
  while true; do
    local missing=0
    for spec in ${CHECKPOINT_SPECS}; do
      IFS=',' read -r label checkpoint <<<"\${spec}"
      if [[ ! -s "\${checkpoint}" ]]; then
        missing=\$((missing + 1))
        echo "== \$(date -Is) waiting missing_checkpoint label=\${label} checkpoint=\${checkpoint} =="
      fi
    done
    if [[ "\${missing}" == "0" ]]; then
      echo "== \$(date -Is) all checkpoints available =="
      return
    fi
    local now elapsed
    now="\$(date +%s)"
    elapsed=\$((now - started))
    if [[ "${WAIT_TIMEOUT_SECONDS}" != "0" && "\${elapsed}" -ge "${WAIT_TIMEOUT_SECONDS}" ]]; then
      echo "timeout waiting for checkpoints after \${elapsed}s" >&2
      exit 1
    fi
    sleep "${WAIT_POLL_SECONDS}"
  done
}

wait_for_checkpoints

python3 - <<'PY'
import json
from pathlib import Path

payload = {
    "schema_version": 1,
    "manifest_type": "q3_sae_promotion_gate_manifest_v1",
    "created_by": "scripts/run_q3_sae_promotion_gate_gpu0.sh",
    "run_name": "${RUN_NAME}",
    "output_base": "${OUTPUT_BASE}",
    "metric_source": "latent_bm25",
    "checkpoints": [
        {"label": item.split(",", 1)[0], "checkpoint": item.split(",", 1)[1]}
        for item in "${CHECKPOINT_SPECS}".split()
    ],
    "datasets": "${DATASETS}".split(),
    "profile": {
        "query_active_k": int("${QUERY_FEATURE_K}"),
        "doc_active_k": int("${DOC_FEATURE_K}"),
        "top_k": int("${TOP_K}"),
        "max_df_ratio": float("${MAX_DF_RATIO}"),
    },
    "latent_bm25": {
        "k1": float("${LATENT_BM25_K1}"),
        "b": float("${LATENT_BM25_B}"),
        "idf_gamma": float("${LATENT_BM25_IDF_GAMMA}"),
        "tf_transform": "${LATENT_BM25_TF_TRANSFORM}",
        "query_transform": "${LATENT_BM25_QUERY_TRANSFORM}",
        "length_mode": "${LATENT_BM25_LENGTH_MODE}",
    },
    "promotion_note": "Use metrics.latent_bm25 for SAE-only promotion. BM25/fusion rows are diagnostics only.",
    "gpu_policy": "GPU0 only",
}
path = Path("${OUTPUT_BASE}") / "q3_sae_promotion_gate_manifest_v1.json"
path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
print(f"wrote manifest {path}")
PY

run_one() {
  local label="\$1"
  local checkpoint="\$2"
  local dataset="\$3"
  local work_root="${OUTPUT_BASE}/\${label}/\${dataset}"
  local output_dir="\${work_root}/eval"
  local eval_json="\${output_dir}/m311_full_corpus_latent_bm25_eval.json"
  local rankings_jsonl="\${output_dir}/m311_full_corpus_latent_bm25_rankings.jsonl"
  local container="${SESSION_NAME}_\${label}_\${dataset}"
  container="\${container//[^A-Za-z0-9_]/_}"

  if [[ "${FORCE}" != "1" && -s "\${eval_json}" && -s "\${rankings_jsonl}" ]]; then
    echo "== \$(date -Is) skip completed label=\${label} dataset=\${dataset} =="
    return
  fi

  echo "== \$(date -Is) start label=\${label} dataset=\${dataset} checkpoint=\${checkpoint} =="
  mkdir -p "\${output_dir}"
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
    python3 scripts/research_sae_m311_full_corpus_latent_bm25_eval.py \
      --corpus-root "${CORPUS_BASE}/\${dataset}" \
      --checkpoint "\${checkpoint}" \
      --output-dir "\${output_dir}" \
      --write-rankings \
      --bm25-cache "\${work_root}/bm25_index_cache.pkl" \
      --top-k "${TOP_K}" \
      --doc-batch-size "${DOC_BATCH_SIZE}" \
      --query-batch-size "${QUERY_BATCH_SIZE}" \
      --doc-active-k "${DOC_FEATURE_K}" \
      --query-active-k "${QUERY_FEATURE_K}" \
      --encode-doc-feature-k "${DOC_FEATURE_K}" \
      --encode-query-feature-k "${QUERY_FEATURE_K}" \
      --max-df-ratio "${MAX_DF_RATIO}" \
      --latent-bm25-k1 "${LATENT_BM25_K1}" \
      --latent-bm25-b "${LATENT_BM25_B}" \
      --latent-bm25-idf-gamma "${LATENT_BM25_IDF_GAMMA}" \
      --latent-bm25-tf-transform "${LATENT_BM25_TF_TRANSFORM}" \
      --latent-bm25-query-transform "${LATENT_BM25_QUERY_TRANSFORM}" \
      --latent-bm25-length-mode "${LATENT_BM25_LENGTH_MODE}" \
      --score-fusion-latent-weight 1.0 \
      --score-fusion-bm25-weight 0.0 \
      --bm25-latent-fusion-mode additive \
      --device cuda \
      --skip-dense
  echo "== \$(date -Is) done label=\${label} dataset=\${dataset} =="
}

for spec in ${CHECKPOINT_SPECS}; do
  IFS=',' read -r label checkpoint <<<"\${spec}"
  for dataset in ${DATASETS}; do
    run_one "\${label}" "\${checkpoint}" "\${dataset}"
  done
done

docker run --rm \
  -e PYTHONPATH=/workspace/scripts \
  -v "${REPO_ROOT}":/workspace \
  -v "${REMOTE_ROOT}":"${REMOTE_ROOT}" \
  -w /workspace \
  "${IMAGE}" \
  python3 scripts/research_sae_q3_gate_report.py \
    --eval-root "${OUTPUT_BASE}" \
    --output-json "${OUTPUT_BASE}/q3_sae_promotion_gate_report.json" \
    --output-md "${OUTPUT_BASE}/q3_sae_promotion_gate_report.md" \
    --output-tsv "${OUTPUT_BASE}/q3_sae_promotion_gate_report.tsv" \
    --metric-source latent_bm25 \
    --datasets ${DATASETS}

echo "==== Q3 SAE-only promotion gate done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"
PID="$(tmux list-panes -t "${SESSION_NAME}" -F '#{pane_pid}' | head -n 1)"
echo "started tmux session=${SESSION_NAME} pid=${PID} log=${LOG_PATH} output_base=${OUTPUT_BASE}"
