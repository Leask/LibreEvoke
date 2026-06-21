#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
  run_ii42_m310b_cached_gate_dataset.sh DATASET DATASET_ROOT OUTPUT_BASE

Environment:
  MAX_QUERIES         Defaults to 0.
  LATENT_WEIGHT       Defaults to 0.35.
  ENCODE_DOC_FEATURE_K
                       Optional encode-time document fixed_k override.
  ENCODE_QUERY_FEATURE_K
                       Optional encode-time query fixed_k override.
  CACHE_PREFIX        Defaults to DATASET.
  CHECKPOINT          Forwarded to M307 builder runner.
  WORK_ROOT           Defaults to /home/huoju.
  REPO_ROOT           Defaults to /home/huoju/Work/II-42-dev.
  DIFFSAE_ROOT        Defaults to /home/huoju/leask/diffsae-codex.

The script runs one cache-miss build and one cache-hit rerun, verifies exact
posting_surface.jsonl parity, then runs the M310 latent BM25 evaluator.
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
OUTPUT_BASE="$3"

MAX_QUERIES="${MAX_QUERIES:-0}"
LATENT_WEIGHT="${LATENT_WEIGHT:-0.35}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-0}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-0}"
CACHE_PREFIX="${CACHE_PREFIX:-${DATASET}}"
WORK_ROOT="${WORK_ROOT:-/home/huoju}"
REPO_ROOT="${REPO_ROOT:-${WORK_ROOT}/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${WORK_ROOT}/leask/diffsae-codex}"

CACHE_ROOT="${OUTPUT_BASE}/cache"
MISS_ROOT="${OUTPUT_BASE}/cache_miss"
HIT_ROOT="${OUTPUT_BASE}/cache_hit"
LOG_PATH="${OUTPUT_BASE}/cached_gate.log"

mkdir -p "${CACHE_ROOT}"
rm -rf "${MISS_ROOT}" "${HIT_ROOT}"

BM25_CACHE="${CACHE_ROOT}/${CACHE_PREFIX}_bm25.jsonl"
SAE_CACHE="${CACHE_ROOT}/${CACHE_PREFIX}_m190_d64_sae.jsonl"
SAE_DF_CACHE="${CACHE_ROOT}/${CACHE_PREFIX}_m190_d64_sae_df.json"

run_gate() {
    local output_root="$1"
    WORK_ROOT="${WORK_ROOT}" \
    REPO_ROOT="${REPO_ROOT}" \
    DIFFSAE_ROOT="${DIFFSAE_ROOT}" \
    MAX_QUERIES="${MAX_QUERIES}" \
    CANDIDATE_K=300 \
    BM25_CANDIDATE_K=300 \
    SAE_CANDIDATE_K=300 \
    LATENT_CANDIDATE_K=300 \
    LATENT_FUSED_CANDIDATE_K=300 \
    LATENT_WEIGHT="${LATENT_WEIGHT}" \
    ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K}" \
    ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K}" \
    BM25_POSTING_CACHE="${BM25_CACHE}" \
    SAE_POSTING_CACHE="${SAE_CACHE}" \
    SAE_DF_CACHE="${SAE_DF_CACHE}" \
    NO_FORCE_POSITIVES=1 \
    "${REPO_ROOT}/scripts/run_ii42_m307_posting_surface_dataset.sh" \
        "${DATASET}" "${DATASET_ROOT}" "${output_root}"
}

{
    start_ts="$(date +%s)"
    echo "[m310b_cached_gate] start $(date -Is)"
    echo "[m310b_cached_gate] dataset=${DATASET}"
    echo "[m310b_cached_gate] dataset_root=${DATASET_ROOT}"
    echo "[m310b_cached_gate] output_base=${OUTPUT_BASE}"
    echo "[m310b_cached_gate] max_queries=${MAX_QUERIES}"
    echo "[m310b_cached_gate] latent_weight=${LATENT_WEIGHT}"
    echo "[m310b_cached_gate] encode_doc_feature_k=${ENCODE_DOC_FEATURE_K}"
    echo "[m310b_cached_gate] encode_query_feature_k=${ENCODE_QUERY_FEATURE_K}"
    echo "[m310b_cached_gate] bm25_cache=${BM25_CACHE}"
    echo "[m310b_cached_gate] sae_cache=${SAE_CACHE}"
    echo "[m310b_cached_gate] sae_df_cache=${SAE_DF_CACHE}"

    run_gate "${MISS_ROOT}"
    miss_ts="$(date +%s)"
    echo "[m310b_cached_gate] cache_miss_done seconds=$((miss_ts - start_ts))"

    run_gate "${HIT_ROOT}"
    hit_ts="$(date +%s)"
    echo "[m310b_cached_gate] cache_hit_done seconds=$((hit_ts - miss_ts))"

    python3 - "${MISS_ROOT}" "${HIT_ROOT}" <<'PY'
import hashlib
import sys
from pathlib import Path

miss = Path(sys.argv[1]) / 'posting_surface.jsonl'
hit = Path(sys.argv[2]) / 'posting_surface.jsonl'
for path in (miss, hit):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f'{path.parent.name} sha256={digest} size={path.stat().st_size}')
if miss.read_bytes() != hit.read_bytes():
    raise SystemExit('posting_surface mismatch')
print('posting_surface exact_match=1')
PY

    docker run --rm --ipc=host \
        -e OUT="${HIT_ROOT}" \
        -v "${WORK_ROOT}:${WORK_ROOT}" \
        -w "${REPO_ROOT}" \
        nvcr.io/nvidia/pytorch:26.03-py3 \
        bash -lc \
        'export PYTHONPATH=scripts; python3 \
            scripts/research_sae_m310_latent_bm25_canary.py \
            --surface-root "${OUT}" \
            --output-json "${OUT}/m310_eval.json" \
            --strict'

    python3 - "${HIT_ROOT}/m310_eval.json" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
metrics = payload['metrics']
metric_names = ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']
for name in [
    'bm25',
    'sae',
    'latent_binary_bm25',
    'bm25_plus_latent_binary_bm25_additive_w0p35',
    'bm25_plus_latent_binary_bm25_additive_w0p5',
]:
    row = metrics[name]
    values = ' '.join(f'{metric}={row[metric]:.6f}' for metric in metric_names)
    print(f'{name} {values}')
PY

    end_ts="$(date +%s)"
    echo "[m310b_cached_gate] done $(date -Is) seconds=$((end_ts - start_ts))"
} 2>&1 | tee "${LOG_PATH}"
