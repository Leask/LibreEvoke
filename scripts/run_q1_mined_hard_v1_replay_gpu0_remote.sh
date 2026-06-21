#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
RUN_ROOT="${RUN_ROOT:-${REMOTE_ROOT}/runs/ii42-rlt-sae-q1-data-mined-hard-v1}"
REPLAY_ROOT="${REPLAY_ROOT:-${RUN_ROOT}/replay_roots}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUN_ROOT}/replay_rankings/d1_b9000_top200}"
CHECKPOINT="${CHECKPOINT:-${REMOTE_ROOT}/runs/ii42-rlt-sae-q1data-d1-old_init-b9000-clean-ce-v1/bm25sae_stageb_best.pt}"
OLD_OUTPUT_ROOT="${OLD_OUTPUT_ROOT:-${RUN_ROOT}/replay_rankings/old_m329_top200}"
OLD_CHECKPOINT="${OLD_CHECKPOINT:-${REMOTE_ROOT}/runs/ii42-rlt-sae-q1-old_init-matched-b9000-clean-ce-v1/bm25sae_stageb_step9000.pt}"
RUN_OLD_REFERENCE="${RUN_OLD_REFERENCE:-0}"
REUSE_EXISTING="${REUSE_EXISTING:-1}"

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
TOP_K="${TOP_K:-200}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-64}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-32}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
DATASETS="${DATASETS:-fiqa nfcorpus scifact}"
SPLITS="${SPLITS:-train gate_dev}"

mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"

DOCKER_BASE=(
  docker run --rm
  --gpus "device=0"
  --shm-size 8g
  --ipc=host
  --ulimit memlock=-1
  --ulimit stack=67108864
  -e CUDA_VISIBLE_DEVICES=0
  -e NVIDIA_VISIBLE_DEVICES=0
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

ready_root() {
  local corpus_root="$1"
  python3 - "$corpus_root" <<'PY'
import json
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
manifest = root / "manifest.json"
if not manifest.is_file():
    raise SystemExit(1)
payload = json.loads(manifest.read_text())
if payload.get("status") != "ready":
    raise SystemExit(1)
for name in ("documents.jsonl", "queries.jsonl", "quality_qrels.json"):
    if not (root / name).is_file():
        raise SystemExit(1)
print(json.dumps({
    "documents": payload.get("documents"),
    "queries": payload.get("queries"),
    "qrel_queries": payload.get("qrel_queries"),
    "qrel_entries": payload.get("qrel_entries"),
}, sort_keys=True))
PY
}

run_one() {
  local label="$1"
  local split="$2"
  local dataset="$3"
  local checkpoint="$4"
  local root="$5"
  local corpus_root="${REPLAY_ROOT}/${split}/${dataset}"
  local output_dir="${root}/${split}/${dataset}/eval"
  local eval_json="${output_dir}/m311_full_corpus_latent_bm25_eval.json"
  local rankings_jsonl="${output_dir}/m311_full_corpus_latent_bm25_rankings.jsonl"
  if ! ready_root "${corpus_root}"; then
    echo "skip ${label} ${split}/${dataset}: replay root not ready"
    return 0
  fi
  if [[ "${REUSE_EXISTING}" == "1" && -s "${eval_json}" && -s "${rankings_jsonl}" ]]; then
    echo "skip ${label} ${split}/${dataset}: existing eval/rankings"
    return 0
  fi
  if [[ ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint for ${label}: ${checkpoint}" >&2
    exit 1
  fi
  mkdir -p "${output_dir}"
  echo "==== ${label} ${split}/${dataset} start $(date -Is) ===="
  echo "corpus_root=${corpus_root}"
  echo "checkpoint=${checkpoint}"
  echo "output_dir=${output_dir}"
  "${DOCKER_BASE[@]}" \
    python3 scripts/research_sae_m311_full_corpus_latent_bm25_eval.py \
      --corpus-root "${corpus_root}" \
      --checkpoint "${checkpoint}" \
      --output-dir "${output_dir}" \
      --top-k "${TOP_K}" \
      --doc-batch-size "${DOC_BATCH_SIZE}" \
      --query-batch-size "${QUERY_BATCH_SIZE}" \
      --doc-active-k "${DOC_ACTIVE_K}" \
      --query-active-k "${QUERY_ACTIVE_K}" \
      --max-df-ratio "${MAX_DF_RATIO}" \
      --device cuda \
      --skip-dense \
      --write-rankings
  echo "==== ${label} ${split}/${dataset} done $(date -Is) ===="
}

main() {
  echo "==== Q1 mined-hard replay start $(date -Is) ===="
  echo "RUN_ROOT=${RUN_ROOT}"
  echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
  echo "CHECKPOINT=${CHECKPOINT}"
  echo "TOP_K=${TOP_K} DOC_BATCH_SIZE=${DOC_BATCH_SIZE} QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE}"
  gpu_guard
  for split in ${SPLITS}; do
    for dataset in ${DATASETS}; do
      run_one d1_b9000 "${split}" "${dataset}" "${CHECKPOINT}" "${OUTPUT_ROOT}"
    done
  done
  if [[ "${RUN_OLD_REFERENCE}" == "1" ]]; then
    for split in ${SPLITS}; do
      for dataset in ${DATASETS}; do
        run_one old_m329 "${split}" "${dataset}" "${OLD_CHECKPOINT}" "${OLD_OUTPUT_ROOT}"
      done
    done
  fi
  echo "==== Q1 mined-hard replay done $(date -Is) ===="
}

main "$@"
