#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
  run_ii42_m307_posting_surface_dataset.sh DATASET DATASET_ROOT OUTPUT_ROOT

Environment:
  QRELS_PATH          Defaults to DATASET_ROOT/quality_qrels.json.
  CHECKPOINT          Required unless the default M190 checkpoint exists.
  DOC_ID_ALIAS_MODE   Defaults to beir_prefix. Use materialized for
                       already-namespaced MTEB task roots.
  QUERY_SHARD_INDEX   Defaults to 0.
  QUERY_SHARD_COUNT   Defaults to 1.
  MAX_QUERIES         Defaults to 0.
  CANDIDATE_K         Defaults to 300.
  BM25_CANDIDATE_K    Defaults to 0.
  SAE_CANDIDATE_K     Defaults to 0.
  LATENT_CANDIDATE_K  Defaults to 0.
  LATENT_FUSED_CANDIDATE_K
                       Defaults to 0.
  LATENT_WEIGHT       Defaults to 1.0.
  LATENT_QUERY_K3     Defaults to 8.0.
  BM25_POSTING_CACHE  Optional query-vocabulary BM25 posting cache path.
  SAE_DF_CACHE        Optional M310 SAE atom DF cache path.
  SAE_POSTING_CACHE   Optional M310 clipped document SAE posting cache path.
  NO_FORCE_POSITIVES  Set to 1 for strict gates without qrel injection.
  DOC_BATCH_SIZE      Defaults to 4096.
  ENCODE_BATCH_SIZE   Defaults to 4096.
  DOC_ACTIVE_K        Defaults to 64.
  QUERY_ACTIVE_K      Defaults to 80.
  ENCODE_DOC_FEATURE_K
                       Optional encode-time document fixed_k override.
  ENCODE_QUERY_FEATURE_K
                       Optional encode-time query fixed_k override.
  DEVICE              Defaults to cuda.
  DOCKER_IMAGE        Defaults to nvcr.io/nvidia/pytorch:26.03-py3.

The script is intended to run on a training node where /home/huoju/leask
contains psql_bm25s_sae, diffsae-codex, data, and runs.
USAGE
}

if [[ "${1:-}" == '-h' || "${1:-}" == '--help' ]]; then
    usage
    exit 0
fi

if [[ "$#" -ne 3 ]]; then
    usage >&2
    exit 2
fi

DATASET="$1"
DATASET_ROOT="$2"
OUTPUT_ROOT="$3"

CHECKPOINT="${CHECKPOINT:-/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt}"
DOC_ID_ALIAS_MODE="${DOC_ID_ALIAS_MODE:-beir_prefix}"
QRELS_PATH="${QRELS_PATH:-${DATASET_ROOT}/quality_qrels.json}"
QUERY_SHARD_INDEX="${QUERY_SHARD_INDEX:-0}"
QUERY_SHARD_COUNT="${QUERY_SHARD_COUNT:-1}"
MAX_QUERIES="${MAX_QUERIES:-0}"
CANDIDATE_K="${CANDIDATE_K:-300}"
BM25_CANDIDATE_K="${BM25_CANDIDATE_K:-0}"
SAE_CANDIDATE_K="${SAE_CANDIDATE_K:-0}"
LATENT_CANDIDATE_K="${LATENT_CANDIDATE_K:-0}"
LATENT_FUSED_CANDIDATE_K="${LATENT_FUSED_CANDIDATE_K:-0}"
LATENT_WEIGHT="${LATENT_WEIGHT:-1.0}"
LATENT_QUERY_K3="${LATENT_QUERY_K3:-8.0}"
BM25_POSTING_CACHE="${BM25_POSTING_CACHE:-}"
SAE_DF_CACHE="${SAE_DF_CACHE:-}"
SAE_POSTING_CACHE="${SAE_POSTING_CACHE:-}"
NO_FORCE_POSITIVES="${NO_FORCE_POSITIVES:-0}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
ENCODE_BATCH_SIZE="${ENCODE_BATCH_SIZE:-4096}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-64}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-80}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-0}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-0}"
DEVICE="${DEVICE:-cuda}"
DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
WORK_ROOT="${WORK_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-${WORK_ROOT}/psql_bm25s_sae}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${WORK_ROOT}/diffsae-codex}"

mkdir -p "${OUTPUT_ROOT}"

LOG_PATH="${OUTPUT_ROOT}/build.log"

echo "[m307_runner] dataset=${DATASET}" | tee "${LOG_PATH}"
echo "[m307_runner] dataset_root=${DATASET_ROOT}" | tee -a "${LOG_PATH}"
echo "[m307_runner] qrels_path=${QRELS_PATH}" | tee -a "${LOG_PATH}"
echo "[m307_runner] checkpoint=${CHECKPOINT}" | tee -a "${LOG_PATH}"
echo "[m307_runner] doc_id_alias_mode=${DOC_ID_ALIAS_MODE}" | tee -a "${LOG_PATH}"
echo "[m307_runner] no_force_positives=${NO_FORCE_POSITIVES}" \
    | tee -a "${LOG_PATH}"
echo "[m307_runner] latent_candidate_k=${LATENT_CANDIDATE_K}" \
    | tee -a "${LOG_PATH}"
echo "[m307_runner] latent_fused_candidate_k=${LATENT_FUSED_CANDIDATE_K}" \
    | tee -a "${LOG_PATH}"
echo "[m307_runner] latent_weight=${LATENT_WEIGHT}" | tee -a "${LOG_PATH}"
echo "[m307_runner] encode_doc_feature_k=${ENCODE_DOC_FEATURE_K}" \
    | tee -a "${LOG_PATH}"
echo "[m307_runner] encode_query_feature_k=${ENCODE_QUERY_FEATURE_K}" \
    | tee -a "${LOG_PATH}"
echo "[m307_runner] bm25_posting_cache=${BM25_POSTING_CACHE}" \
    | tee -a "${LOG_PATH}"
echo "[m307_runner] sae_df_cache=${SAE_DF_CACHE}" | tee -a "${LOG_PATH}"
echo "[m307_runner] sae_posting_cache=${SAE_POSTING_CACHE}" \
    | tee -a "${LOG_PATH}"
echo "[m307_runner] shard=${QUERY_SHARD_INDEX}/${QUERY_SHARD_COUNT}" \
    | tee -a "${LOG_PATH}"

docker run --rm --gpus all --ipc=host \
    --user "$(id -u):$(id -g)" \
    -e DATASET="${DATASET}" \
    -e DATASET_ROOT="${DATASET_ROOT}" \
    -e QRELS_PATH="${QRELS_PATH}" \
    -e CHECKPOINT="${CHECKPOINT}" \
    -e DOC_ID_ALIAS_MODE="${DOC_ID_ALIAS_MODE}" \
    -e OUTPUT_ROOT="${OUTPUT_ROOT}" \
    -e QUERY_SHARD_INDEX="${QUERY_SHARD_INDEX}" \
    -e QUERY_SHARD_COUNT="${QUERY_SHARD_COUNT}" \
    -e MAX_QUERIES="${MAX_QUERIES}" \
    -e CANDIDATE_K="${CANDIDATE_K}" \
    -e BM25_CANDIDATE_K="${BM25_CANDIDATE_K}" \
    -e SAE_CANDIDATE_K="${SAE_CANDIDATE_K}" \
    -e LATENT_CANDIDATE_K="${LATENT_CANDIDATE_K}" \
    -e LATENT_FUSED_CANDIDATE_K="${LATENT_FUSED_CANDIDATE_K}" \
    -e LATENT_WEIGHT="${LATENT_WEIGHT}" \
    -e LATENT_QUERY_K3="${LATENT_QUERY_K3}" \
    -e BM25_POSTING_CACHE="${BM25_POSTING_CACHE}" \
    -e SAE_DF_CACHE="${SAE_DF_CACHE}" \
    -e SAE_POSTING_CACHE="${SAE_POSTING_CACHE}" \
    -e NO_FORCE_POSITIVES="${NO_FORCE_POSITIVES}" \
    -e DOC_BATCH_SIZE="${DOC_BATCH_SIZE}" \
    -e ENCODE_BATCH_SIZE="${ENCODE_BATCH_SIZE}" \
    -e DOC_ACTIVE_K="${DOC_ACTIVE_K}" \
    -e QUERY_ACTIVE_K="${QUERY_ACTIVE_K}" \
    -e ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K}" \
    -e ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K}" \
    -e DEVICE="${DEVICE}" \
    -v "${WORK_ROOT}:${WORK_ROOT}" \
    -v "${DIFFSAE_ROOT}:/diffsae-codex" \
    -w "${REPO_ROOT}" \
    "${DOCKER_IMAGE}" \
    bash -lc '
set -euo pipefail
extra_args=()
if [ "${NO_FORCE_POSITIVES}" = "1" ]; then
    extra_args+=(--no-force-positives)
fi
if [ -n "${SAE_DF_CACHE}" ]; then
    extra_args+=(--sae-df-cache "${SAE_DF_CACHE}")
fi
if [ -n "${BM25_POSTING_CACHE}" ]; then
    extra_args+=(--bm25-posting-cache "${BM25_POSTING_CACHE}")
fi
if [ -n "${SAE_POSTING_CACHE}" ]; then
    extra_args+=(--sae-posting-cache "${SAE_POSTING_CACHE}")
fi
test -f "${DATASET_ROOT}/documents.jsonl"
test -f "${DATASET_ROOT}/queries.jsonl"
test -f "${QRELS_PATH}"
test -f "${CHECKPOINT}"
PYTHONPATH=scripts:/diffsae-codex/src python3 \
    scripts/research_sae_m307_build_posting_surface.py \
    --dataset "${DATASET}" \
    --dataset-root "${DATASET_ROOT}" \
    --qrels-path "${QRELS_PATH}" \
    --doc-id-alias-mode "${DOC_ID_ALIAS_MODE}" \
    --checkpoint "${CHECKPOINT}" \
    --output-root "${OUTPUT_ROOT}" \
    --query-shard-index "${QUERY_SHARD_INDEX}" \
    --query-shard-count "${QUERY_SHARD_COUNT}" \
    --max-queries "${MAX_QUERIES}" \
    --candidate-k "${CANDIDATE_K}" \
    --bm25-candidate-k "${BM25_CANDIDATE_K}" \
    --sae-candidate-k "${SAE_CANDIDATE_K}" \
    --latent-candidate-k "${LATENT_CANDIDATE_K}" \
    --latent-fused-candidate-k "${LATENT_FUSED_CANDIDATE_K}" \
    --latent-weight "${LATENT_WEIGHT}" \
    --latent-query-k3 "${LATENT_QUERY_K3}" \
    --doc-batch-size "${DOC_BATCH_SIZE}" \
    --encode-batch-size "${ENCODE_BATCH_SIZE}" \
    --doc-active-k "${DOC_ACTIVE_K}" \
    --query-active-k "${QUERY_ACTIVE_K}" \
    --encode-doc-feature-k "${ENCODE_DOC_FEATURE_K}" \
    --encode-query-feature-k "${ENCODE_QUERY_FEATURE_K}" \
    --device "${DEVICE}" \
    "${extra_args[@]}"
' 2>&1 | tee -a "${LOG_PATH}"

python3 - <<'PY' "${OUTPUT_ROOT}/posting_surface_summary.json" \
    | tee -a "${LOG_PATH}"
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding='utf-8'))
if payload.get('query_count', 0) <= 0:
    raise SystemExit('summary has no queries')
if payload.get('positive_count', 0) <= 0:
    raise SystemExit('summary has no positive labels')
if payload.get('output_rows', 0) != payload.get('query_count', -1):
    raise SystemExit('output row count does not match query count')
print('[m307_runner] summary_ok '
      f"queries={payload['query_count']} "
      f"positive_coverage={payload['positive_coverage']:.6f} "
      f"selected_docs={payload['selected_doc_count']}")
PY
