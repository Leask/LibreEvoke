#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_embed_scripts}"
RUN_ROOT="${RUN_ROOT:-${REMOTE_ROOT}/runs/ii42-rlt-sae-q1-data-mined-hard-v1}"
TEXT_ROOT="${TEXT_ROOT:-${RUN_ROOT}/text_candidate_roots_h160_clean}"
OUT_ROOT="${OUT_ROOT:-${RUN_ROOT}/embedded_candidate_roots_h160_clean}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_mined_hard_v1_h160_embed_gpu0.log}"

MODEL_ID="${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"
DOC_BATCH="${DOC_BATCH:-24}"
QUERY_BATCH="${QUERY_BATCH:-128}"
ENCODE_BUFFER_SIZE="${ENCODE_BUFFER_SIZE:-4096}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-512}"
MAX_TEXT_CHARS="${MAX_TEXT_CHARS:-6000}"
IMAGE="${IMAGE:-q1-pplx-embed:st}"
RUN_BENCH="${RUN_BENCH:-1}"
BENCH_SAMPLE_ROWS="${BENCH_SAMPLE_ROWS:-512}"
BENCH_DOC_BATCHES="${BENCH_DOC_BATCHES:-16 24 32}"
BENCH_QUERY_BATCHES="${BENCH_QUERY_BATCHES:-64 128 192}"
SPLITS="${SPLITS:-train gate_dev heldout}"

mkdir -p "${OUT_ROOT}" "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 mined-hard H160 pplx embedding start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "text_root=${TEXT_ROOT}"
echo "output_root=${OUT_ROOT}"
echo "log_path=${LOG_PATH}"
echo "model_id=${MODEL_ID}"
echo "selected_batches documents=${DOC_BATCH} queries=${QUERY_BATCH}"
echo "encode_buffer_size=${ENCODE_BUFFER_SIZE}"
echo "gpu_policy=host GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

DOCKER_BASE=(
  docker run --rm
  --gpus "device=0"
  --shm-size 8g
  -e CUDA_VISIBLE_DEVICES=0
  -e NVIDIA_VISIBLE_DEVICES=0
  -e HF_HOME="${REMOTE_ROOT}/hf-cache"
  -e HF_HUB_CACHE="${REMOTE_ROOT}/hf-cache/hub"
  -e TRANSFORMERS_CACHE="${REMOTE_ROOT}/hf-cache/transformers"
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
  -w "${SCRIPT_ROOT}"
  "${IMAGE}"
)

echo "---- host GPU state before container ----"
nvidia-smi -L
nvidia-smi

echo "---- container CUDA guard ----"
"${DOCKER_BASE[@]}" python3 -c '
import torch
assert torch.cuda.is_available(), "CUDA is not available in the container"
count = torch.cuda.device_count()
assert count == 1, f"container must see exactly one GPU, saw {count}"
print("container_device_count", count)
print("container_device_name", torch.cuda.get_device_name(0))
'

bench_file() {
  local label="$1"
  local input_path="$2"
  local batches="$3"
  echo "---- bench ${label} start $(date -Is) ----"
  echo "input=${input_path}"
  echo "batch_sizes=${batches}"
  "${DOCKER_BASE[@]}" \
    python3 benchmark_pplx_embed_batches.py \
      --input "${input_path}" \
      --model-id "${MODEL_ID}" \
      --device cuda \
      --sample-rows "${BENCH_SAMPLE_ROWS}" \
      --batch-sizes ${batches} \
      --warmup-batch-size 8 \
      --trust-remote-code \
      --max-seq-length "${MAX_SEQ_LENGTH}" \
      --max-text-chars "${MAX_TEXT_CHARS}"
  echo "---- bench ${label} done $(date -Is) ----"
}

copy_sidecars_and_manifest() {
  local split="$1"
  local in_dir="$2"
  local out_dir="$3"
  mkdir -p "${out_dir}"
  for name in candidate_rows.jsonl quality_qrels.json; do
    if [[ -f "${in_dir}/${name}" ]]; then
      cp -f "${in_dir}/${name}" "${out_dir}/${name}"
    fi
  done

  python3 - "${split}" "${in_dir}/manifest.json" "${out_dir}/manifest.json" "${out_dir}" "${MODEL_ID}" "${DOC_BATCH}" "${QUERY_BATCH}" "${MAX_SEQ_LENGTH}" "${MAX_TEXT_CHARS}" <<'PY'
import json
import pathlib
import sys
from datetime import datetime, timezone

split, src_s, dst_s, out_s, model_id, doc_batch, query_batch, max_seq, max_chars = sys.argv[1:]
src = pathlib.Path(src_s)
dst = pathlib.Path(dst_s)
out_dir = pathlib.Path(out_s)
manifest = json.loads(src.read_text(encoding="utf-8")) if src.exists() else {}
manifest["split"] = split
manifest["embedding_status"] = "embedded_pplx_sentence_transformer"
manifest["candidate_k"] = 160
manifest["embedding"] = {
    "batch_size_documents": int(doc_batch),
    "batch_size_queries": int(query_batch),
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "max_seq_length": int(max_seq),
    "max_text_chars": int(max_chars),
    "model_id": model_id,
    "normalize": False,
    "runner": "scripts/research_sae_m130_st_embed_jsonl.py",
}
outputs = dict(manifest.get("outputs") or {})
outputs.update({
    "candidate_rows": str(out_dir / "candidate_rows.jsonl"),
    "documents": str(out_dir / "documents.jsonl"),
    "queries": str(out_dir / "queries.jsonl"),
    "quality_qrels": str(out_dir / "quality_qrels.json"),
})
manifest["outputs"] = outputs
dst.write_text(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

embed_file() {
  local label="$1"
  local input_path="$2"
  local output_path="$3"
  local batch_size="$4"
  echo "---- embed ${label} start $(date -Is) ----"
  echo "input=${input_path}"
  echo "output=${output_path}"
  echo "batch_size=${batch_size}"
  "${DOCKER_BASE[@]}" \
    python3 research_sae_m130_st_embed_jsonl.py \
      --input "${input_path}" \
      --output "${output_path}" \
      --model-id "${MODEL_ID}" \
      --batch-size "${batch_size}" \
      --encode-buffer-size "${ENCODE_BUFFER_SIZE}" \
      --device cuda \
      --trust-remote-code \
      --max-seq-length "${MAX_SEQ_LENGTH}" \
      --max-text-chars "${MAX_TEXT_CHARS}" \
      --resume \
      --progress-every 1000
  echo "---- embed ${label} done $(date -Is) ----"
}

write_root_manifest() {
  python3 - "${OUT_ROOT}" "${MODEL_ID}" "${DOC_BATCH}" "${QUERY_BATCH}" "${MAX_SEQ_LENGTH}" "${MAX_TEXT_CHARS}" <<'PY'
import json
import pathlib
import sys
from datetime import datetime, timezone

out_root, model_id, doc_batch, query_batch, max_seq, max_chars = sys.argv[1:]
out = pathlib.Path(out_root)
manifest = {
    "artifact_id": "Q1-DATA-MINED-HARD-H160-CLEAN-PPLX-EMBEDDED-CANDIDATE-ROOTS",
    "embedding_status": "ready",
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "model_id": model_id,
    "normalize": False,
    "runner": "scripts/research_sae_m130_st_embed_jsonl.py",
    "batch_size_documents": int(doc_batch),
    "batch_size_queries": int(query_batch),
    "candidate_k": 160,
    "max_seq_length": int(max_seq),
    "max_text_chars": int(max_chars),
    "splits": {
        "train": str(out / "q1_train_pplx_candidate_root_h160_clean"),
        "gate_dev": str(out / "q1_gate_dev_pplx_candidate_root_h160_clean"),
        "heldout": str(out / "q1_heldout_pplx_candidate_root_h160_clean"),
    },
}
(out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

if [[ "${RUN_BENCH}" == "1" ]]; then
  bench_file "train/documents" "${TEXT_ROOT}/q1_train_text_candidate_root/documents.jsonl" "${BENCH_DOC_BATCHES}"
  bench_file "train/queries" "${TEXT_ROOT}/q1_train_text_candidate_root/queries.jsonl" "${BENCH_QUERY_BATCHES}"
fi

for split in ${SPLITS}; do
  in_dir="${TEXT_ROOT}/q1_${split}_text_candidate_root"
  out_dir="${OUT_ROOT}/q1_${split}_pplx_candidate_root_h160_clean"
  if [[ ! -d "${in_dir}" ]]; then
    echo "missing input split directory: ${in_dir}" >&2
    exit 1
  fi
  copy_sidecars_and_manifest "${split}" "${in_dir}" "${out_dir}"
  embed_file "${split}/documents" "${in_dir}/documents.jsonl" "${out_dir}/documents.jsonl" "${DOC_BATCH}"
  embed_file "${split}/queries" "${in_dir}/queries.jsonl" "${out_dir}/queries.jsonl" "${QUERY_BATCH}"
done

write_root_manifest

echo "---- output row counts ----"
for path in "${OUT_ROOT}"/*/documents.jsonl "${OUT_ROOT}"/*/queries.jsonl; do
  [[ -f "${path}" ]] || continue
  printf "%s " "${path}"
  wc -l < "${path}"
done

echo "==== Q1 mined-hard H160 pplx embedding done $(date -Is) ===="
