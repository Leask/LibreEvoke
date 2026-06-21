#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-trec-qrels-fusion-gate-v1}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_trec_qrels_fusion_gate_m311_gpu0.log}"
TREC_ROOT_BASE="${TREC_ROOT_BASE:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-trec-sensitivity-v2/roots}"

STEP7000_CHECKPOINT="${STEP7000_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt}"
SOUP_B625_CHECKPOINT="${SOUP_B625_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-soup-step7000-cont-lr2e6-v1/checkpoints/soup-b625-s1500w1875-s2000w1875.pt}"

CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-step7000=${STEP7000_CHECKPOINT} soup_b625=${SOUP_B625_CHECKPOINT}}"
TREC_ROOT_SPECS="${TREC_ROOT_SPECS:-trec2019_g01=${TREC_ROOT_BASE}/trec_g01_ce_w1/train trec2020_g01=${TREC_ROOT_BASE}/trec_g01_ce_w1/eval}"
BM25_WEIGHTS="${BM25_WEIGHTS:-0.45 0.46 0.47 0.50}"
SAE_WEIGHT="${SAE_WEIGHT:-1.0}"
FORCE="${FORCE:-0}"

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

mkdir -p "${LOG_DIR}" "${RUN_ROOT}"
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

safe_name() {
  printf '%s' "$1" | tr -c 'A-Za-z0-9_' '_'
}

weight_name() {
  printf '%s' "$1" | tr '.' 'p'
}

gpu_guard() {
  echo "---- host GPU state ----"
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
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

check_root() {
  local root="$1"
  for name in documents.jsonl queries.jsonl quality_qrels.json; do
    if [[ ! -s "${root}/${name}" ]]; then
      echo "missing ${root}/${name}" >&2
      exit 1
    fi
  done
}

run_one() {
  local checkpoint_label="$1"
  local checkpoint_path="$2"
  local root_label="$3"
  local root_path="$4"
  local bm25_weight="$5"
  local bm25_label
  bm25_label="$(weight_name "${bm25_weight}")"

  local output_dir="${RUN_ROOT}/eval/${checkpoint_label}/bm25w${bm25_label}/${root_label}"
  local eval_json="${output_dir}/m311_full_corpus_latent_bm25_eval.json"
  local rankings_jsonl="${output_dir}/m311_full_corpus_latent_bm25_rankings.jsonl"
  local bm25_cache="${RUN_ROOT}/bm25_cache/${root_label}.pkl"

  if [[ "${FORCE}" != "1" && -s "${eval_json}" && -s "${rankings_jsonl}" ]]; then
    echo "skip completed ${checkpoint_label} bm25w=${bm25_weight} root=${root_label}"
    return 0
  fi

  mkdir -p "${output_dir}" "$(dirname "${bm25_cache}")"
  echo "==== TREC qrels gate ${checkpoint_label} bm25w=${bm25_weight} ${root_label} start $(date -Is) ===="
  echo "checkpoint=${checkpoint_path}"
  echo "root=${root_path}"
  echo "output_dir=${output_dir}"
  "${DOCKER_BASE[@]}" \
    python3 scripts/research_sae_m311_full_corpus_latent_bm25_eval.py \
      --corpus-root "${root_path}" \
      --checkpoint "${checkpoint_path}" \
      --output-dir "${output_dir}" \
      --write-rankings \
      --bm25-cache "${bm25_cache}" \
      --score-fusion-latent-weight "${SAE_WEIGHT}" \
      --score-fusion-bm25-weight "${bm25_weight}" \
      --doc-active-k "${DOC_ACTIVE_K}" \
      --query-active-k "${QUERY_ACTIVE_K}" \
      --max-df-ratio "${MAX_DF_RATIO}" \
      --top-k "${TOP_K}" \
      --query-batch-size "${QUERY_BATCH_SIZE}" \
      --doc-batch-size "${DOC_BATCH_SIZE}" \
      --latent-bm25-k1 "${LATENT_BM25_K1}" \
      --latent-bm25-b "${LATENT_BM25_B}" \
      --latent-bm25-idf-gamma "${LATENT_BM25_IDF_GAMMA}" \
      --latent-bm25-tf-transform "${LATENT_BM25_TF_TRANSFORM}" \
      --latent-bm25-query-transform "${LATENT_BM25_QUERY_TRANSFORM}" \
      --latent-bm25-length-mode "${LATENT_BM25_LENGTH_MODE}" \
      --device cuda \
      --skip-dense
  echo "==== TREC qrels gate ${checkpoint_label} bm25w=${bm25_weight} ${root_label} done $(date -Is) ===="
}

summarize() {
  local summary_jsonl="${RUN_ROOT}/trec_qrels_fusion_gate_summary.jsonl"
  local summary_tsv="${RUN_ROOT}/trec_qrels_fusion_gate_summary.tsv"
  python3 - "${RUN_ROOT}" "${summary_jsonl}" "${summary_tsv}" <<'PY'
from __future__ import annotations

import json
import pathlib
import sys

run_root = pathlib.Path(sys.argv[1])
summary_jsonl = pathlib.Path(sys.argv[2])
summary_tsv = pathlib.Path(sys.argv[3])

rows = []
for path in sorted(run_root.glob("eval/*/bm25w*/*/m311_full_corpus_latent_bm25_eval.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = (payload.get("metrics") or {}).get("bm25_latent_bm25_score_fusion") or {}
    bm25 = (payload.get("metrics") or {}).get("bm25") or {}
    latent = (payload.get("metrics") or {}).get("latent_bm25") or {}
    root_label = path.parent.name
    bm25_label = path.parent.parent.name.replace("bm25w", "").replace("p", ".")
    checkpoint_label = path.parent.parent.parent.name
    row = {
        "checkpoint": checkpoint_label,
        "bm25_weight": float(bm25_label),
        "root": root_label,
        "mrr@20": metrics.get("mrr@20"),
        "ndcg@10": metrics.get("ndcg@10"),
        "recall@100": metrics.get("recall@100"),
        "map@100": metrics.get("map@100"),
        "bm25_mrr@20": bm25.get("mrr@20"),
        "latent_mrr@20": latent.get("mrr@20"),
        "queries": (payload.get("data") or {}).get("queries_with_embedding_and_relevance"),
        "path": str(path),
    }
    rows.append(row)

rows.sort(key=lambda r: (str(r["root"]), str(r["checkpoint"]), float(r["bm25_weight"])))
with summary_jsonl.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")

headers = [
    "root", "checkpoint", "bm25_weight", "mrr@20", "ndcg@10",
    "recall@100", "map@100", "bm25_mrr@20", "latent_mrr@20", "queries",
]
with summary_tsv.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(headers) + "\n")
    for row in rows:
        handle.write("\t".join("" if row.get(key) is None else str(row.get(key)) for key in headers) + "\n")

print(json.dumps({"summary_jsonl": str(summary_jsonl), "summary_tsv": str(summary_tsv), "rows": len(rows)}, indent=2, sort_keys=True))
for row in rows:
    print(json.dumps(row, sort_keys=True))
PY
}

main() {
  echo "==== Q1 TREC qrels fusion gate M311 start $(date -Is) ===="
  echo "run_root=${RUN_ROOT}"
  echo "log_path=${LOG_PATH}"
  echo "checkpoint_specs=${CHECKPOINT_SPECS}"
  echo "trec_root_specs=${TREC_ROOT_SPECS}"
  echo "bm25_weights=${BM25_WEIGHTS}"
  gpu_guard

  for checkpoint_spec in ${CHECKPOINT_SPECS}; do
    checkpoint_label="${checkpoint_spec%%=*}"
    checkpoint_path="${checkpoint_spec#*=}"
    checkpoint_label="$(safe_name "${checkpoint_label}")"
    if [[ ! -s "${checkpoint_path}" ]]; then
      echo "missing checkpoint: ${checkpoint_path}" >&2
      exit 1
    fi
    for root_spec in ${TREC_ROOT_SPECS}; do
      root_label="${root_spec%%=*}"
      root_path="${root_spec#*=}"
      root_label="$(safe_name "${root_label}")"
      check_root "${root_path}"
      for bm25_weight in ${BM25_WEIGHTS}; do
        run_one "${checkpoint_label}" "${checkpoint_path}" "${root_label}" "${root_path}" "${bm25_weight}"
      done
    done
  done

  summarize
  echo "---- host GPU state after run ----"
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
  echo "==== Q1 TREC qrels fusion gate M311 done $(date -Is) ===="
}

main "$@"
