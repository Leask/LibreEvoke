#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
BEIR_ROOT="${BEIR_ROOT:-${REMOTE_ROOT}/data/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-${REMOTE_ROOT}/runs/m150-beir-full-pplx}"
RUN_ROOT="${RUN_ROOT:-${REMOTE_ROOT}/runs/ii42-qa-missing-family-eval-smoke-simple-c6-v1}"
CHECKPOINT="${CHECKPOINT:-${REMOTE_ROOT}/runs/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
EMBED_IMAGE="${EMBED_IMAGE:-q1-pplx-embed:st}"
EVAL_IMAGE="${EVAL_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
DATASETS="${DATASETS:-trec-covid scidocs cqadupstack}"
SESSION="${SESSION:-ii42_qa_missing_family_eval_smoke_simple_c6_gpu0_v1}"
LOG_PATH="${LOG_PATH:-${REMOTE_ROOT}/logs/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${REMOTE_ROOT}/logs/${SESSION}.host.sh}"
MAX_EVAL_QUERIES="${MAX_EVAL_QUERIES:-256}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-128}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE:-2048}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE:-64}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
PPLX_MODEL_ID="${PPLX_MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
PPLX_MAX_SEQ_LENGTH="${PPLX_MAX_SEQ_LENGTH:-384}"
PPLX_MAX_TEXT_CHARS="${PPLX_MAX_TEXT_CHARS:-4000}"

remote_cmd=(
  env
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "BEIR_ROOT=${BEIR_ROOT}"
  "MATERIALIZED_ROOT=${MATERIALIZED_ROOT}"
  "RUN_ROOT=${RUN_ROOT}"
  "CHECKPOINT=${CHECKPOINT}"
  "DIFFSAE_DIR=${DIFFSAE_DIR}"
  "EMBED_IMAGE=${EMBED_IMAGE}"
  "EVAL_IMAGE=${EVAL_IMAGE}"
  "DATASETS=${DATASETS}"
  "SESSION=${SESSION}"
  "LOG_PATH=${LOG_PATH}"
  "HOST_SCRIPT=${HOST_SCRIPT}"
  "MAX_EVAL_QUERIES=${MAX_EVAL_QUERIES}"
  "QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE}"
  "EVAL_DOC_BATCH_SIZE=${EVAL_DOC_BATCH_SIZE}"
  "EVAL_QUERY_BATCH_SIZE=${EVAL_QUERY_BATCH_SIZE}"
  "DOC_ACTIVE_K=${DOC_ACTIVE_K}"
  "QUERY_ACTIVE_K=${QUERY_ACTIVE_K}"
  "MAX_DF_RATIO=${MAX_DF_RATIO}"
  "PPLX_MODEL_ID=${PPLX_MODEL_ID}"
  "PPLX_MAX_SEQ_LENGTH=${PPLX_MAX_SEQ_LENGTH}"
  "PPLX_MAX_TEXT_CHARS=${PPLX_MAX_TEXT_CHARS}"
  bash -s
)
printf -v remote_command '%q ' "${remote_cmd[@]}"

ssh "${REMOTE_HOST}" "${remote_command}" <<'REMOTE'
set -Eeuo pipefail

mkdir -p "$(dirname "${LOG_PATH}")" "${RUN_ROOT}"
if tmux has-session -t "${SESSION}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi
for path in \
  "${CHECKPOINT}" \
  "${DIFFSAE_DIR}/src/diffsae/__init__.py" \
  "${REPO_ROOT}/scripts/research_sae_prepare_official_beir_dataset.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_st_embed_jsonl.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py"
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
mkdir -p "${RUN_ROOT}"
cat >"${RUN_ROOT}/EVAL_SMOKE_DO_NOT_DELETE.md" <<EOF
# QA Missing-Family Eval Smoke

This directory contains heldout-style BEIR all-test evaluation artifacts for
II-42 QA missing-family diagnosis.

- Root: ${RUN_ROOT}
- Materialized root: ${MATERIALIZED_ROOT}
- Checkpoint: ${CHECKPOINT}
- Datasets: ${DATASETS}
- Max eval queries per dataset: ${MAX_EVAL_QUERIES}
- GPU policy: GPU0 only
- Started: $(date -Is)

This uses BEIR test qrels for evaluation only. Do not use these qrels as train
rows.
EOF

echo "==== QA missing-family eval smoke start $(date -Is) ===="
echo "run_root=${RUN_ROOT}"
echo "checkpoint=${CHECKPOINT}"
echo "datasets=${DATASETS}"
echo "max_eval_queries=${MAX_EVAL_QUERIES}"
echo "gpu_policy=GPU0 only"

run_dataset() {
  local dataset="$1"
  local work_root="${RUN_ROOT}/all-test/${dataset}"
  local source_root="${MATERIALIZED_ROOT}/${dataset}"
  local safe_dataset="${dataset//[^A-Za-z0-9_]/_}"
  local embed_container="${SESSION}_embed_${safe_dataset}"
  local eval_container="${SESSION}_eval_${safe_dataset}"

  echo "---- dataset ${dataset} start $(date -Is) ----"
  mkdir -p "${work_root}"
  for path in \
    "${source_root}/documents.jsonl" \
    "${source_root}/queries.jsonl"
  do
    if [[ ! -s "${path}" ]]; then
      echo "missing materialized input for ${dataset}: ${path}" >&2
      exit 1
    fi
  done

  python3 scripts/research_sae_prepare_official_beir_dataset.py \
    --beir-root "${BEIR_ROOT}" \
    --dataset "${dataset}" \
    --output-root "${work_root}" \
    --split-name all-test \
    --qrel-split test \
    --qrel-doc-id-prefix "beir15:${dataset}:d:" \
    --qrel-query-id-prefix "beir15:${dataset}:q:" \
    --max-eval-queries "${MAX_EVAL_QUERIES}"

  ln -f "${source_root}/documents.jsonl" "${work_root}/documents.jsonl" \
    || ln -sf "${source_root}/documents.jsonl" "${work_root}/documents.jsonl"

  if [[ ! -s "${work_root}/queries.jsonl" ]]; then
    docker run --rm \
      --name "${embed_container}" \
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
      "${EMBED_IMAGE}" \
      python3 scripts/research_sae_m130_st_embed_jsonl.py \
        --input "${work_root}/queries.input.jsonl" \
        --output "${work_root}/queries.jsonl" \
        --model-id "${PPLX_MODEL_ID}" \
        --batch-size "${QUERY_BATCH_SIZE}" \
        --encode-buffer-size "${QUERY_BATCH_SIZE}" \
        --device cuda \
        --trust-remote-code \
        --max-seq-length "${PPLX_MAX_SEQ_LENGTH}" \
        --max-text-chars "${PPLX_MAX_TEXT_CHARS}" \
        --resume \
        --progress-every 1000
  fi

  docker run --rm \
    --name "${eval_container}" \
    --gpus "device=0" \
    --shm-size 8g \
    --ipc=host \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "${REPO_ROOT}:/workspace" \
    -v "${DIFFSAE_DIR}:/diffsae-codex" \
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
    -w /workspace \
    "${EVAL_IMAGE}" \
    bash -lc "
set -Eeuo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
read SAE_WEIGHT BM25_WEIGHT < <(
  python3 scripts/research_sae_checkpoint_scales.py '${CHECKPOINT}'
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
  --corpus-root '${work_root}' \
  --checkpoint '${CHECKPOINT}' \
  --output-dir '${work_root}/eval_simple_c6' \
  --write-rankings \
  --bm25-cache '${work_root}/bm25_index_cache.pkl' \
  --score-fusion-sae-weight \"\$SAE_WEIGHT\" \
  --score-fusion-bm25-weight \"\$BM25_WEIGHT\" \
  --doc-active-k '${DOC_ACTIVE_K}' \
  --query-active-k '${QUERY_ACTIVE_K}' \
  --max-df-ratio '${MAX_DF_RATIO}' \
  --query-batch-size '${EVAL_QUERY_BATCH_SIZE}' \
  --doc-batch-size '${EVAL_DOC_BATCH_SIZE}' \
  --device cuda
"

  echo "---- dataset ${dataset} done $(date -Is) ----"
}

for dataset in ${DATASETS}; do
  run_dataset "${dataset}"
done

python3 - <<PY
import json
from pathlib import Path
root = Path("${RUN_ROOT}") / "all-test"
rows = {}
for dataset in "${DATASETS}".split():
    path = root / dataset / "eval_simple_c6" / "m110_full_corpus_index_eval.json"
    if path.exists():
        rows[dataset] = json.loads(path.read_text(encoding="utf-8"))
summary = {
    "checkpoint": "${CHECKPOINT}",
    "datasets": sorted(rows),
    "run_root": "${RUN_ROOT}",
}
(Path("${RUN_ROOT}") / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(summary, sort_keys=True), flush=True)
PY

echo "==== QA missing-family eval smoke done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux_cmd=(
  env
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "BEIR_ROOT=${BEIR_ROOT}"
  "MATERIALIZED_ROOT=${MATERIALIZED_ROOT}"
  "RUN_ROOT=${RUN_ROOT}"
  "CHECKPOINT=${CHECKPOINT}"
  "DIFFSAE_DIR=${DIFFSAE_DIR}"
  "EMBED_IMAGE=${EMBED_IMAGE}"
  "EVAL_IMAGE=${EVAL_IMAGE}"
  "DATASETS=${DATASETS}"
  "SESSION=${SESSION}"
  "MAX_EVAL_QUERIES=${MAX_EVAL_QUERIES}"
  "QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE}"
  "EVAL_DOC_BATCH_SIZE=${EVAL_DOC_BATCH_SIZE}"
  "EVAL_QUERY_BATCH_SIZE=${EVAL_QUERY_BATCH_SIZE}"
  "DOC_ACTIVE_K=${DOC_ACTIVE_K}"
  "QUERY_ACTIVE_K=${QUERY_ACTIVE_K}"
  "MAX_DF_RATIO=${MAX_DF_RATIO}"
  "PPLX_MODEL_ID=${PPLX_MODEL_ID}"
  "PPLX_MAX_SEQ_LENGTH=${PPLX_MAX_SEQ_LENGTH}"
  "PPLX_MAX_TEXT_CHARS=${PPLX_MAX_TEXT_CHARS}"
  bash "${HOST_SCRIPT}"
)
printf -v tmux_command '%q ' "${tmux_cmd[@]}"
tmux_command="${tmux_command}2>&1 | tee $(printf '%q' "${LOG_PATH}")"
tmux new-session -d -s "${SESSION}" "${tmux_command}"

PID="$(tmux list-panes -t "${SESSION}" -F '#{pane_pid}' | head -n 1)"
echo "started ${SESSION}"
echo "pid=${PID}"
echo "log=${LOG_PATH}"
echo "run_root=${RUN_ROOT}"
echo "host_script=${HOST_SCRIPT}"
REMOTE
