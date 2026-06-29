#!/usr/bin/env bash
set -Eeuo pipefail

# Materialize BEIR official source data into PPLX-embedded JSONL roots.
# This is data preparation only. It runs sequentially in a detached tmux
# session on remote GPU0 and is safe to resume per dataset.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
BEIR_ROOT="${BEIR_ROOT:-${REMOTE_ROOT}/data/beir_official}"
OUT_ROOT="${OUT_ROOT:-${RUNS_ROOT}/m150-beir-full-pplx}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-q1-pplx-embed:st}"

DATASETS="${DATASETS:-arguana climate-fever cqadupstack dbpedia-entity fever fiqa hotpotqa msmarco nfcorpus nq quora scidocs scifact trec-covid webis-touche2020}"
SESSION="${SESSION:-ii42_qa_beir_pplx_materialize_missing_gpu0_v1}"
CONTAINER_PREFIX="${CONTAINER_PREFIX:-${SESSION}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

PPLX_MODEL_ID="${PPLX_MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-32}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-128}"
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE:-1024}"
PPLX_MAX_SEQ_LENGTH="${PPLX_MAX_SEQ_LENGTH:-384}"
PPLX_MAX_TEXT_CHARS="${PPLX_MAX_TEXT_CHARS:-4000}"
SYNTHETIC_QUERY_LIMIT="${SYNTHETIC_QUERY_LIMIT:-50000}"
SYNTHETIC_QUERY_STRIDE="${SYNTHETIC_QUERY_STRIDE:-100}"
PROGRESS_EVERY="${PROGRESS_EVERY:-5000}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
RESUME_PREFIX_LINES="${RESUME_PREFIX_LINES:-1}"

remote_cmd=(
  env
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "RUNS_ROOT=${RUNS_ROOT}"
  "BEIR_ROOT=${BEIR_ROOT}"
  "OUT_ROOT=${OUT_ROOT}"
  "LOG_ROOT=${LOG_ROOT}"
  "IMAGE=${IMAGE}"
  "DATASETS=${DATASETS}"
  "SESSION=${SESSION}"
  "CONTAINER_PREFIX=${CONTAINER_PREFIX}"
  "LOG_PATH=${LOG_PATH}"
  "HOST_SCRIPT=${HOST_SCRIPT}"
  "PPLX_MODEL_ID=${PPLX_MODEL_ID}"
  "DOC_BATCH_SIZE=${DOC_BATCH_SIZE}"
  "QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE}"
  "ENCODE_BUFFER_SIZE=${ENCODE_BUFFER_SIZE}"
  "PPLX_MAX_SEQ_LENGTH=${PPLX_MAX_SEQ_LENGTH}"
  "PPLX_MAX_TEXT_CHARS=${PPLX_MAX_TEXT_CHARS}"
  "SYNTHETIC_QUERY_LIMIT=${SYNTHETIC_QUERY_LIMIT}"
  "SYNTHETIC_QUERY_STRIDE=${SYNTHETIC_QUERY_STRIDE}"
  "PROGRESS_EVERY=${PROGRESS_EVERY}"
  "FORCE_PREPARE=${FORCE_PREPARE}"
  "RESUME_PREFIX_LINES=${RESUME_PREFIX_LINES}"
  bash -s
)
printf -v remote_command '%q ' "${remote_cmd[@]}"

ssh "${REMOTE_HOST}" "${remote_command}" <<'REMOTE'
set -Eeuo pipefail

mkdir -p "${LOG_ROOT}" "${OUT_ROOT}"
if tmux has-session -t "${SESSION}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_m150_prepare_beir_dataset.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_st_embed_jsonl.py" \
  "${BEIR_ROOT}/SOURCE_DATA_DO_NOT_DELETE.md"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

cd "${REPO_ROOT}"
mkdir -p "${OUT_ROOT}"

cat >"${OUT_ROOT}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF
# BEIR PPLX Embedded Data: Do Not Delete

This directory contains PPLX-embedded BEIR data used by II-42 QA/Q1/Q2/Qa
retrieval experiments.

- Root: ${OUT_ROOT}
- Source BEIR root: ${BEIR_ROOT}
- Generated/updated: $(date -Is)
- Model: ${PPLX_MODEL_ID}
- GPU policy: GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0
- Document batch size: ${DOC_BATCH_SIZE}
- Query batch size: ${QUERY_BATCH_SIZE}
- Encode buffer size: ${ENCODE_BUFFER_SIZE}
- Max sequence length: ${PPLX_MAX_SEQ_LENGTH}
- Max text chars: ${PPLX_MAX_TEXT_CHARS}

Do not delete this directory unless all dependent candidate roots, training
checkpoints, reports, and manifests are intentionally retired or known to be
reproducible from this root and the logged command.
EOF
touch "${OUT_ROOT}/.TRAINING_DATA_DO_NOT_DELETE"

echo "==== BEIR PPLX materialization start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "beir_root=${BEIR_ROOT}"
echo "out_root=${OUT_ROOT}"
echo "datasets=${DATASETS}"
echo "image=${IMAGE}"
echo "doc_batch=${DOC_BATCH_SIZE} query_batch=${QUERY_BATCH_SIZE}"
echo "encode_buffer_size=${ENCODE_BUFFER_SIZE}"
echo "max_seq_length=${PPLX_MAX_SEQ_LENGTH} max_text_chars=${PPLX_MAX_TEXT_CHARS}"
echo "force_prepare=${FORCE_PREPARE}"
echo "resume_prefix_lines=${RESUME_PREFIX_LINES}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

run_dataset() {
  local dataset="$1"
  local work_root="${OUT_ROOT}/${dataset}"
  local safe_dataset="${dataset//[^A-Za-z0-9_]/_}"
  local container="${CONTAINER_PREFIX}_${safe_dataset}"

  echo "---- dataset ${dataset} start $(date -Is) ----"
  if [[ -e "${work_root}/.materialized_done" \
        && -s "${work_root}/documents.jsonl" \
        && -s "${work_root}/queries.jsonl" ]]; then
    echo "skip completed dataset=${dataset} work_root=${work_root}"
    return
  fi
  if docker ps -a --format '{{.Names}}' | grep -qx "${container}"; then
    echo "container already exists: ${container}" >&2
    exit 1
  fi
  for path in \
    "${BEIR_ROOT}/${dataset}/corpus.jsonl" \
    "${BEIR_ROOT}/${dataset}/queries.jsonl"
  do
    if [[ ! -s "${path}" ]]; then
      echo "missing source for ${dataset}: ${path}" >&2
      exit 1
    fi
  done
  if ! compgen -G "${BEIR_ROOT}/${dataset}/qrels/*.tsv" >/dev/null; then
    echo "missing qrels for ${dataset}: ${BEIR_ROOT}/${dataset}/qrels/*.tsv" >&2
    exit 1
  fi

  if [[ "${FORCE_PREPARE}" != "1" \
        && -s "${work_root}/documents.input.jsonl" \
        && -s "${work_root}/queries.input.jsonl" ]]; then
    echo "skip prepare existing inputs dataset=${dataset} work_root=${work_root}"
  else
    python3 scripts/research_sae_m150_prepare_beir_dataset.py \
      --beir-root "${BEIR_ROOT}" \
      --dataset "${dataset}" \
      --output-root "${OUT_ROOT}" \
      --max-text-chars "${PPLX_MAX_TEXT_CHARS}" \
      --synthetic-query-limit "${SYNTHETIC_QUERY_LIMIT}" \
      --synthetic-query-stride "${SYNTHETIC_QUERY_STRIDE}"
  fi

  cat >"${work_root}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF
# BEIR PPLX Embedded Dataset: Do Not Delete

Dataset: ${dataset}
Root: ${work_root}
Source: ${BEIR_ROOT}/${dataset}
Model: ${PPLX_MODEL_ID}
Generated/updated: $(date -Is)
GPU policy: GPU0 only

This directory is generated training/evaluation data for II-42 retrieval
experiments. It can be resumed, but should not be deleted casually.
EOF

  docker run --rm \
    --name "${container}" \
    --gpus "device=0" \
    --shm-size 8g \
    --ipc=host \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e HF_HOME="${REMOTE_ROOT}/hf-cache" \
    -e HF_HUB_CACHE="${REMOTE_ROOT}/hf-cache/hub" \
    -e TRANSFORMERS_CACHE="${REMOTE_ROOT}/hf-cache/transformers" \
    -e PYTHONPATH="${REPO_ROOT}/scripts" \
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
    -v "${REPO_ROOT}:${REPO_ROOT}" \
    -w "${REPO_ROOT}" \
    "${IMAGE}" \
    bash -lc "
set -Eeuo pipefail
resume_prefix_args=()
if [[ '${RESUME_PREFIX_LINES}' == '1' ]]; then
  resume_prefix_args+=(--resume-prefix-lines)
fi
python3 scripts/research_sae_m130_st_embed_jsonl.py \
  --input '${work_root}/documents.input.jsonl' \
  --output '${work_root}/documents.jsonl' \
  --model-id '${PPLX_MODEL_ID}' \
  --batch-size '${DOC_BATCH_SIZE}' \
  --encode-buffer-size '${ENCODE_BUFFER_SIZE}' \
  --device cuda \
  --trust-remote-code \
  --max-seq-length '${PPLX_MAX_SEQ_LENGTH}' \
  --max-text-chars '${PPLX_MAX_TEXT_CHARS}' \
  --resume \
  \"\${resume_prefix_args[@]}\" \
  --progress-every '${PROGRESS_EVERY}'
python3 scripts/research_sae_m130_st_embed_jsonl.py \
  --input '${work_root}/queries.input.jsonl' \
  --output '${work_root}/queries.jsonl' \
  --model-id '${PPLX_MODEL_ID}' \
  --batch-size '${QUERY_BATCH_SIZE}' \
  --encode-buffer-size '${ENCODE_BUFFER_SIZE}' \
  --device cuda \
  --trust-remote-code \
  --max-seq-length '${PPLX_MAX_SEQ_LENGTH}' \
  --max-text-chars '${PPLX_MAX_TEXT_CHARS}' \
  --resume \
  \"\${resume_prefix_args[@]}\" \
  --progress-every '${PROGRESS_EVERY}'
"

  python3 - <<PY
import json
from pathlib import Path
root = Path("${work_root}")
def count(path):
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())
summary = {
    "dataset": "${dataset}",
    "documents": count(root / "documents.jsonl"),
    "documents_input": count(root / "documents.input.jsonl"),
    "queries": count(root / "queries.jsonl"),
    "queries_input": count(root / "queries.input.jsonl"),
    "root": str(root),
}
(root / "materialized_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(summary, sort_keys=True), flush=True)
PY
  date -Is >"${work_root}/.materialized_done"
  echo "---- dataset ${dataset} done $(date -Is) ----"
}

for dataset in ${DATASETS}; do
  run_dataset "${dataset}"
done

python3 - <<PY
import json
from pathlib import Path
root = Path("${OUT_ROOT}")
datasets = "${DATASETS}".split()
summaries = {}
for dataset in datasets:
    path = root / dataset / "materialized_summary.json"
    if path.exists():
        summaries[dataset] = json.loads(path.read_text(encoding="utf-8"))
manifest = {
    "datasets": summaries,
    "out_root": str(root),
    "source_beir_root": "${BEIR_ROOT}",
}
(root / "beir_pplx_materialized_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({"manifest": str(root / "beir_pplx_materialized_manifest.json"), "datasets": sorted(summaries)}, sort_keys=True), flush=True)
PY

echo "==== BEIR PPLX materialization done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux_cmd=(
  env
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "RUNS_ROOT=${RUNS_ROOT}"
  "BEIR_ROOT=${BEIR_ROOT}"
  "OUT_ROOT=${OUT_ROOT}"
  "LOG_ROOT=${LOG_ROOT}"
  "IMAGE=${IMAGE}"
  "DATASETS=${DATASETS}"
  "SESSION=${SESSION}"
  "CONTAINER_PREFIX=${CONTAINER_PREFIX}"
  "PPLX_MODEL_ID=${PPLX_MODEL_ID}"
  "DOC_BATCH_SIZE=${DOC_BATCH_SIZE}"
  "QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE}"
  "ENCODE_BUFFER_SIZE=${ENCODE_BUFFER_SIZE}"
  "PPLX_MAX_SEQ_LENGTH=${PPLX_MAX_SEQ_LENGTH}"
  "PPLX_MAX_TEXT_CHARS=${PPLX_MAX_TEXT_CHARS}"
  "SYNTHETIC_QUERY_LIMIT=${SYNTHETIC_QUERY_LIMIT}"
  "SYNTHETIC_QUERY_STRIDE=${SYNTHETIC_QUERY_STRIDE}"
  "PROGRESS_EVERY=${PROGRESS_EVERY}"
  "FORCE_PREPARE=${FORCE_PREPARE}"
  "RESUME_PREFIX_LINES=${RESUME_PREFIX_LINES}"
  bash "${HOST_SCRIPT}"
)
printf -v tmux_command '%q ' "${tmux_cmd[@]}"
tmux_command="${tmux_command}2>&1 | tee $(printf '%q' "${LOG_PATH}")"
tmux new-session -d -s "${SESSION}" "${tmux_command}"

PID="$(tmux list-panes -t "${SESSION}" -F '#{pane_pid}' | head -n 1)"
echo "started ${SESSION}"
echo "pid=${PID}"
echo "log=${LOG_PATH}"
echo "output=${OUT_ROOT}"
echo "host_script=${HOST_SCRIPT}"
REMOTE
