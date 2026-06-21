#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

CHECKPOINT="${CHECKPOINT:?CHECKPOINT is required}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/${RUN_NAME}.log}"
CORPUS_BASE="${CORPUS_BASE:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"

DOC_ACTIVE_K="${DOC_ACTIVE_K:-64}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-32}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
TOP_K="${TOP_K:-100}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
LATENT_BM25_K1="${LATENT_BM25_K1:-1.2}"
LATENT_BM25_B="${LATENT_BM25_B:-0.75}"
LATENT_BM25_IDF_GAMMA="${LATENT_BM25_IDF_GAMMA:-1.0}"
LATENT_BM25_TF_TRANSFORM="${LATENT_BM25_TF_TRANSFORM:-sqrt}"
LATENT_BM25_QUERY_TRANSFORM="${LATENT_BM25_QUERY_TRANSFORM:-sqrt}"
LATENT_BM25_LENGTH_MODE="${LATENT_BM25_LENGTH_MODE:-sum}"
FORCE="${FORCE:-0}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

DOCKER_BASE=(
  docker run --rm
  --gpus "device=0"
  --shm-size 8g
  --ipc=host
  --ulimit memlock=-1
  --ulimit stack=67108864
  -e CUDA_VISIBLE_DEVICES=0
  -e NVIDIA_VISIBLE_DEVICES=0
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e PYTHONPATH="${SCRIPT_ROOT}/scripts:${REMOTE_ROOT}/diffsae-codex/src"
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
  -w "${SCRIPT_ROOT}"
  "${IMAGE}"
)

gpu_guard() {
  echo "---- host GPU state ----"
  nvidia-smi
  echo "---- container CUDA guard ----"
  "${DOCKER_BASE[@]}" python3 -c '
import torch
assert torch.cuda.is_available(), "CUDA is not available"
count = torch.cuda.device_count()
assert count == 1, f"container must see exactly one GPU, saw {count}"
print("container_device_count", count)
print("container_device_name", torch.cuda.get_device_name(0))
'
}

run_one() {
  local dataset="$1"
  local corpus_root="${CORPUS_BASE}/${dataset}"
  local work_root="${RUNS_ROOT}/${RUN_NAME}/${dataset}"
  local output_dir="${work_root}/eval"
  local eval_json="${output_dir}/m311_full_corpus_latent_bm25_eval.json"
  local rankings_jsonl="${output_dir}/m311_full_corpus_latent_bm25_rankings.jsonl"

  if [[ ! -s "${corpus_root}/documents.jsonl" || ! -s "${corpus_root}/queries.jsonl" || ! -s "${corpus_root}/quality_qrels.json" ]]; then
    echo "missing corpus root files: ${corpus_root}" >&2
    exit 1
  fi
  if [[ "${FORCE}" != "1" && -s "${eval_json}" && -s "${rankings_jsonl}" ]]; then
    echo "skip completed ${dataset}: ${output_dir}"
    return 0
  fi

  mkdir -p "${output_dir}"
  echo "==== M311 smoke ${RUN_NAME}/${dataset} start $(date -Is) ===="
  echo "corpus_root=${corpus_root}"
  echo "checkpoint=${CHECKPOINT}"
  echo "output_dir=${output_dir}"
  "${DOCKER_BASE[@]}" bash -lc "
set -euo pipefail
read SAE_WEIGHT BM25_WEIGHT < <(python3 scripts/research_sae_checkpoint_scales.py '${CHECKPOINT}')
python3 scripts/research_sae_m311_full_corpus_latent_bm25_eval.py \
  --corpus-root '${corpus_root}' \
  --checkpoint '${CHECKPOINT}' \
  --output-dir '${output_dir}' \
  --write-rankings \
  --bm25-cache '${work_root}/bm25_index_cache.pkl' \
  --score-fusion-latent-weight \"\${SAE_WEIGHT}\" \
  --score-fusion-bm25-weight \"\${BM25_WEIGHT}\" \
  --doc-active-k '${DOC_ACTIVE_K}' \
  --query-active-k '${QUERY_ACTIVE_K}' \
  --max-df-ratio '${MAX_DF_RATIO}' \
  --top-k '${TOP_K}' \
  --query-batch-size '${QUERY_BATCH_SIZE}' \
  --doc-batch-size '${DOC_BATCH_SIZE}' \
  --latent-bm25-k1 '${LATENT_BM25_K1}' \
  --latent-bm25-b '${LATENT_BM25_B}' \
  --latent-bm25-idf-gamma '${LATENT_BM25_IDF_GAMMA}' \
  --latent-bm25-tf-transform '${LATENT_BM25_TF_TRANSFORM}' \
  --latent-bm25-query-transform '${LATENT_BM25_QUERY_TRANSFORM}' \
  --latent-bm25-length-mode '${LATENT_BM25_LENGTH_MODE}' \
  --device cuda \
  --skip-dense
"
  echo "==== M311 smoke ${RUN_NAME}/${dataset} done $(date -Is) ===="
}

main() {
  if [[ ! -s "${CHECKPOINT}" ]]; then
    echo "missing checkpoint: ${CHECKPOINT}" >&2
    exit 1
  fi
  echo "==== Q1 mined-hard M311 smoke start $(date -Is) ===="
  echo "run_name=${RUN_NAME}"
  echo "checkpoint=${CHECKPOINT}"
  echo "datasets=${DATASETS}"
  echo "top_k=${TOP_K} doc_active_k=${DOC_ACTIVE_K} query_active_k=${QUERY_ACTIVE_K} max_df_ratio=${MAX_DF_RATIO}"
  echo "log_path=${LOG_PATH}"
  gpu_guard
  for dataset in ${DATASETS}; do
    run_one "${dataset}"
  done
  echo "==== Q1 mined-hard M311 smoke done $(date -Is) ===="
}

main "$@"
