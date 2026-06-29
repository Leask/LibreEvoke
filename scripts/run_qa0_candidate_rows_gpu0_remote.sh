#!/usr/bin/env bash
set -Eeuo pipefail

# Qa0 data preparation on the remote GPU0 host.
#
# This builds qrels-backed BEIR train/dev/test candidate rows, then materializes
# the Qa root layout and manifests. It starts one detached tmux session and
# never kills an existing session/container with the same name.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
EMBED_IMAGE="${EMBED_IMAGE:-q1-pplx-embed:st}"

SESSION="${SESSION:-ii42_qa0_candidate_rows_gpu0_v1}"
CONTAINER="${CONTAINER:-${SESSION}_docker}"
LOG_PATH="${LOG_PATH:-${OUTPUT_ROOT}/logs/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${OUTPUT_ROOT}/logs/${SESSION}.host.sh}"

BEIR_ROOT="${BEIR_ROOT:-${REMOTE_ROOT}/data/beir_official}"
OFFICIAL_ROOT="${OFFICIAL_ROOT:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
CANDIDATE_K="${CANDIDATE_K:-160}"
SOURCE_TOP_K="${SOURCE_TOP_K:-200}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
EMBED_QUERY_BATCH_SIZE="${EMBED_QUERY_BATCH_SIZE:-128}"
PPLX_MODEL_ID="${PPLX_MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
PPLX_MAX_SEQ_LENGTH="${PPLX_MAX_SEQ_LENGTH:-512}"
PPLX_MAX_TEXT_CHARS="${PPLX_MAX_TEXT_CHARS:-6000}"

QA_TRAIN_SPECS="${QA_TRAIN_SPECS:-fiqa:train,nfcorpus:train,scifact:train}"
QA_DEV_SPECS="${QA_DEV_SPECS:-fiqa:dev,nfcorpus:dev}"
QA_FINAL_SPECS="${QA_FINAL_SPECS:-fiqa:test,nfcorpus:test,scifact:test}"

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  DIFFSAE_ROOT="${DIFFSAE_ROOT}" \
  RUNS_ROOT="${RUNS_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  LOG_ROOT="${LOG_ROOT}" \
  IMAGE="${IMAGE}" \
  EMBED_IMAGE="${EMBED_IMAGE}" \
  SESSION="${SESSION}" \
  CONTAINER="${CONTAINER}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  BEIR_ROOT="${BEIR_ROOT}" \
  OFFICIAL_ROOT="${OFFICIAL_ROOT}" \
  CANDIDATE_K="${CANDIDATE_K}" \
  SOURCE_TOP_K="${SOURCE_TOP_K}" \
  DOC_BATCH_SIZE="${DOC_BATCH_SIZE}" \
  QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE}" \
  EMBED_QUERY_BATCH_SIZE="${EMBED_QUERY_BATCH_SIZE}" \
  PPLX_MODEL_ID="${PPLX_MODEL_ID}" \
  PPLX_MAX_SEQ_LENGTH="${PPLX_MAX_SEQ_LENGTH}" \
  PPLX_MAX_TEXT_CHARS="${PPLX_MAX_TEXT_CHARS}" \
  QA_TRAIN_SPECS="${QA_TRAIN_SPECS}" \
  QA_DEV_SPECS="${QA_DEV_SPECS}" \
  QA_FINAL_SPECS="${QA_FINAL_SPECS}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/data" "${OUTPUT_ROOT}/manifests" "${LOG_ROOT}"

if tmux has-session -t "${SESSION}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi
if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
  echo "docker container already exists: ${CONTAINER}" >&2
  exit 1
fi

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Qa0 candidate rows start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "repo=${REPO_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "log_path=${LOG_PATH}"
echo "train_specs=${QA_TRAIN_SPECS}"
echo "dev_specs=${QA_DEV_SPECS}"
  echo "final_specs=${QA_FINAL_SPECS}"
  echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "eval_image=${IMAGE}"
echo "embed_image=${EMBED_IMAGE}"

for path in \
  "${REPO_ROOT}/scripts/research_sae_prepare_official_beir_dataset.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_st_embed_jsonl.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_build_pplx_candidate_rows.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_build_roots.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

DOCKER_BASE=(
  docker run --rm
  --name "${CONTAINER}"
  --gpus "device=0"
  --shm-size 8g
  --ipc=host
  --ulimit memlock=-1
  --ulimit stack=67108864
  -e CUDA_VISIBLE_DEVICES=0
  -e NVIDIA_VISIBLE_DEVICES=0
  -e PYTHONUNBUFFERED=1
  -e HF_HOME="${REMOTE_ROOT}/hf-cache"
  -e HF_HUB_CACHE="${REMOTE_ROOT}/hf-cache/hub"
  -e TRANSFORMERS_CACHE="${REMOTE_ROOT}/hf-cache/transformers"
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src"
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
  -v "${REPO_ROOT}:${REPO_ROOT}"
  -w "${REPO_ROOT}"
  "${IMAGE}"
)

EMBED_DOCKER_BASE=(
  docker run --rm
  --name "${CONTAINER}_embed"
  --gpus "device=0"
  --shm-size 8g
  --ipc=host
  -e CUDA_VISIBLE_DEVICES=0
  -e NVIDIA_VISIBLE_DEVICES=0
  -e PYTHONUNBUFFERED=1
  -e HF_HOME="${REMOTE_ROOT}/hf-cache"
  -e HF_HUB_CACHE="${REMOTE_ROOT}/hf-cache/hub"
  -e TRANSFORMERS_CACHE="${REMOTE_ROOT}/hf-cache/transformers"
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src"
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
  -v "${REPO_ROOT}:${REPO_ROOT}"
  -w "${REPO_ROOT}"
  "${EMBED_IMAGE}"
)

"${DOCKER_BASE[@]}" python3 - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA is not available in container'
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
print('container_cuda_device_count', torch.cuda.device_count(), flush=True)
print('container_cuda_device_name', torch.cuda.get_device_name(0), flush=True)
PY

"${EMBED_DOCKER_BASE[@]}" python3 - <<'PY'
import sentence_transformers
import torch
assert torch.cuda.is_available(), 'CUDA is not available in embed container'
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
print('embed_sentence_transformers', sentence_transformers.__version__, flush=True)
print('embed_cuda_device_name', torch.cuda.get_device_name(0), flush=True)
PY

run_spec() {
  local role="$1"
  local dataset="$2"
  local qrel_split="$3"
  local surface="${OUTPUT_ROOT}/data/qa0_surfaces/${role}/${dataset}_${qrel_split}"
  local rankings="${OUTPUT_ROOT}/data/qa0_rankings/${role}/${dataset}_${qrel_split}"
  local candidate="${OUTPUT_ROOT}/data/qa0_candidate_roots/${role}/${dataset}_${qrel_split}"
  local official_docs="${OFFICIAL_ROOT}/${dataset}/documents.jsonl"
  local doc_prefix="beir15:${dataset}:d:"
  local query_prefix="beir15:${dataset}:q:"

  echo "---- prepare ${role}/${dataset}:${qrel_split} $(date -Is) ----"
  if [[ ! -s "${BEIR_ROOT}/${dataset}/qrels/${qrel_split}.tsv" ]]; then
    echo "missing qrels split: ${BEIR_ROOT}/${dataset}/qrels/${qrel_split}.tsv" >&2
    exit 1
  fi
  if [[ ! -s "${official_docs}" ]]; then
    echo "missing reusable official documents: ${official_docs}" >&2
    exit 1
  fi

  mkdir -p "${surface}" "${rankings}" "${candidate}"
  python3 "${REPO_ROOT}/scripts/research_sae_prepare_official_beir_dataset.py" \
    --beir-root "${BEIR_ROOT}" \
    --dataset "${dataset}" \
    --output-root "${surface}" \
    --split-name "qa0-${role}-${dataset}-${qrel_split}" \
    --qrel-split "${qrel_split}" \
    --qrel-doc-id-prefix "${doc_prefix}" \
    --qrel-query-id-prefix "${query_prefix}"
  ln -f "${official_docs}" "${surface}/documents.jsonl" \
    || ln -sf "${official_docs}" "${surface}/documents.jsonl"

  "${EMBED_DOCKER_BASE[@]}" bash -lc "
set -Eeuo pipefail
export PYTHONPATH='${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src'
python3 scripts/research_sae_m130_st_embed_jsonl.py \
  --input '${surface}/queries.input.jsonl' \
  --output '${surface}/queries.jsonl' \
  --model-id '${PPLX_MODEL_ID}' \
  --batch-size '${EMBED_QUERY_BATCH_SIZE}' \
  --device cuda \
  --trust-remote-code \
  --max-seq-length '${PPLX_MAX_SEQ_LENGTH}' \
  --max-text-chars '${PPLX_MAX_TEXT_CHARS}' \
  --resume \
  --progress-every 1000
"
  "${DOCKER_BASE[@]}" bash -lc "
set -Eeuo pipefail
export PYTHONPATH='${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src'
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
  --corpus-root '${surface}' \
  --output-dir '${rankings}' \
  --skip-sae \
  --write-rankings \
  --bm25-cache '${surface}/bm25_index_cache.pkl' \
  --doc-batch-size '${DOC_BATCH_SIZE}' \
  --query-batch-size '${QUERY_BATCH_SIZE}' \
  --device cuda
python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \
  --embedding-root '${surface}' \
  --rankings '${rankings}/m110_full_corpus_rankings.jsonl' \
  --output-root '${candidate}' \
  --candidate-k '${CANDIDATE_K}' \
  --source-top-k '${SOURCE_TOP_K}' \
  --split '${role}' \
  --source-family 'qa0_beir_${role}_${dataset}_${qrel_split}' \
  --teacher-dense-weight 1.0 \
  --teacher-fusion-rank-weight 0.3 \
  --teacher-bm25-rank-weight 0.1
"
  echo "---- done ${role}/${dataset}:${qrel_split} $(date -Is) ----"
}

train_args=()
for spec in ${QA_TRAIN_SPECS//,/ }; do
  dataset="${spec%%:*}"
  qrel_split="${spec#*:}"
  run_spec train "${dataset}" "${qrel_split}"
  train_args+=(--train-root "${dataset}_${qrel_split}=${OUTPUT_ROOT}/data/qa0_candidate_roots/train/${dataset}_${qrel_split}")
done

dev_args=()
for spec in ${QA_DEV_SPECS//,/ }; do
  dataset="${spec%%:*}"
  qrel_split="${spec#*:}"
  run_spec dev "${dataset}" "${qrel_split}"
  dev_args+=(--dev-root "${dataset}_${qrel_split}=${OUTPUT_ROOT}/data/qa0_candidate_roots/dev/${dataset}_${qrel_split}")
done

final_args=()
for spec in ${QA_FINAL_SPECS//,/ }; do
  dataset="${spec%%:*}"
  qrel_split="${spec#*:}"
  run_spec test "${dataset}" "${qrel_split}"
  final_args+=(--final-root "${dataset}_${qrel_split}=${OUTPUT_ROOT}/data/qa0_candidate_roots/test/${dataset}_${qrel_split}")
done

python3 "${REPO_ROOT}/scripts/research_sae_qa_build_roots.py" \
  --output-root "${OUTPUT_ROOT}" \
  --force \
  --no-default-roots \
  "${train_args[@]}" \
  "${dev_args[@]}" \
  "${final_args[@]}"

echo "==== Qa0 candidate rows done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' \
DIFFSAE_ROOT='${DIFFSAE_ROOT}' RUNS_ROOT='${RUNS_ROOT}' \
OUTPUT_ROOT='${OUTPUT_ROOT}' LOG_ROOT='${LOG_ROOT}' IMAGE='${IMAGE}' \
EMBED_IMAGE='${EMBED_IMAGE}' \
SESSION='${SESSION}' CONTAINER='${CONTAINER}' LOG_PATH='${LOG_PATH}' \
BEIR_ROOT='${BEIR_ROOT}' OFFICIAL_ROOT='${OFFICIAL_ROOT}' \
CANDIDATE_K='${CANDIDATE_K}' SOURCE_TOP_K='${SOURCE_TOP_K}' \
DOC_BATCH_SIZE='${DOC_BATCH_SIZE}' QUERY_BATCH_SIZE='${QUERY_BATCH_SIZE}' \
EMBED_QUERY_BATCH_SIZE='${EMBED_QUERY_BATCH_SIZE}' \
PPLX_MODEL_ID='${PPLX_MODEL_ID}' \
PPLX_MAX_SEQ_LENGTH='${PPLX_MAX_SEQ_LENGTH}' \
PPLX_MAX_TEXT_CHARS='${PPLX_MAX_TEXT_CHARS}' \
QA_TRAIN_SPECS='${QA_TRAIN_SPECS}' QA_DEV_SPECS='${QA_DEV_SPECS}' \
QA_FINAL_SPECS='${QA_FINAL_SPECS}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
