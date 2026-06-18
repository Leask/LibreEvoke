#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'USAGE'
Usage:
  run_ii42_m310b_cached_gate_sharded_dataset.sh DATASET DATASET_ROOT OUTPUT_BASE

Environment:
  SHARD_QUERY_COUNT  Defaults to 500.
  SHARD_PARALLELISM  Defaults to 1.
  LATENT_WEIGHT      Defaults to 0.35.
  KEEP_SURFACES      Defaults to 0.
  CLEAN_CACHES       Defaults to 1.
  CLEAN_BM25_SHARDS  Defaults to 1.
  CHECKPOINT         Forwarded to M307 builder runner.
  WORK_ROOT          Defaults to /home/huoju.
  REPO_ROOT          Defaults to /home/huoju/Work/II-42-dev.
  DIFFSAE_ROOT       Defaults to /home/huoju/leask/diffsae-codex.

The runner builds one query shard at a time, evaluates it, deletes the large
posting_surface.jsonl by default, and finally merges shard metrics with a
query-weighted average. This avoids materializing two full posting surfaces
for large BEIR roots.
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

SHARD_QUERY_COUNT="${SHARD_QUERY_COUNT:-500}"
SHARD_PARALLELISM="${SHARD_PARALLELISM:-1}"
LATENT_WEIGHT="${LATENT_WEIGHT:-0.35}"
KEEP_SURFACES="${KEEP_SURFACES:-0}"
CLEAN_CACHES="${CLEAN_CACHES:-1}"
CLEAN_BM25_SHARDS="${CLEAN_BM25_SHARDS:-1}"
CACHE_PREFIX="${CACHE_PREFIX:-${DATASET}}"
WORK_ROOT="${WORK_ROOT:-/home/huoju}"
REPO_ROOT="${REPO_ROOT:-${WORK_ROOT}/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${WORK_ROOT}/leask/diffsae-codex}"

CACHE_ROOT="${OUTPUT_BASE}/cache"
SHARD_ROOT="${OUTPUT_BASE}/shards"
EVAL_ROOT="${OUTPUT_BASE}/shard_evals"
FINAL_ROOT="${OUTPUT_BASE}/cache_hit"
LOG_PATH="${OUTPUT_BASE}/sharded_cached_gate.log"

mkdir -p "${CACHE_ROOT}" "${SHARD_ROOT}" "${EVAL_ROOT}" "${FINAL_ROOT}"

query_count="$(
    python3 - "${DATASET_ROOT}/quality_qrels.json" <<'PY'
import json
import sys
from pathlib import Path

qrels = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
print(sum(1 for values in qrels.values() if values))
PY
)"
if [[ "${query_count}" -le 0 ]]; then
    echo "no evaluable queries: ${DATASET_ROOT}" >&2
    exit 1
fi
if [[ "${SHARD_QUERY_COUNT}" -le 0 ]]; then
    echo "SHARD_QUERY_COUNT must be positive" >&2
    exit 1
fi
if [[ "${SHARD_PARALLELISM}" -le 0 ]]; then
    echo "SHARD_PARALLELISM must be positive" >&2
    exit 1
fi
shard_count=$(( (query_count + SHARD_QUERY_COUNT - 1) / SHARD_QUERY_COUNT ))

{
    started="$(date +%s)"
    echo "[m310b_sharded_gate] start $(date -Is)"
    echo "[m310b_sharded_gate] dataset=${DATASET}"
    echo "[m310b_sharded_gate] dataset_root=${DATASET_ROOT}"
    echo "[m310b_sharded_gate] output_base=${OUTPUT_BASE}"
    echo "[m310b_sharded_gate] query_count=${query_count}"
    echo "[m310b_sharded_gate] shard_query_count=${SHARD_QUERY_COUNT}"
    echo "[m310b_sharded_gate] shard_count=${shard_count}"
    echo "[m310b_sharded_gate] shard_parallelism=${SHARD_PARALLELISM}"
    echo "[m310b_sharded_gate] latent_weight=${LATENT_WEIGHT}"

    eval_files=()
    run_shard() {
        local shard="$1"
        shard_name="$(printf 'shard_%04d' "${shard}")"
        shard_output="${SHARD_ROOT}/${shard_name}"
        shard_eval="${EVAL_ROOT}/${shard_name}.m310_eval.json"
        bm25_cache="${CACHE_ROOT}/${CACHE_PREFIX}_${shard_name}_bm25.jsonl"
        sae_cache="${CACHE_ROOT}/${CACHE_PREFIX}_m190_d64_sae.jsonl"
        sae_df_cache="${CACHE_ROOT}/${CACHE_PREFIX}_m190_d64_sae_df.json"

        if [[ -s "${shard_eval}" ]]; then
            echo "[m310b_sharded_gate] skip shard=${shard} existing_eval=1"
            return 0
        fi

        echo "[m310b_sharded_gate] shard=${shard}/${shard_count} start $(date -Is)"
        rm -rf "${shard_output}"
        mkdir -p "${shard_output}"
        WORK_ROOT="${WORK_ROOT}" \
        REPO_ROOT="${REPO_ROOT}" \
        DIFFSAE_ROOT="${DIFFSAE_ROOT}" \
        QUERY_SHARD_INDEX="${shard}" \
        QUERY_SHARD_COUNT="${shard_count}" \
        MAX_QUERIES=0 \
        CANDIDATE_K=300 \
        BM25_CANDIDATE_K=300 \
        SAE_CANDIDATE_K=300 \
        LATENT_CANDIDATE_K=300 \
        LATENT_FUSED_CANDIDATE_K=300 \
        LATENT_WEIGHT="${LATENT_WEIGHT}" \
        BM25_POSTING_CACHE="${bm25_cache}" \
        SAE_POSTING_CACHE="${sae_cache}" \
        SAE_DF_CACHE="${sae_df_cache}" \
        NO_FORCE_POSITIVES=1 \
        "${REPO_ROOT}/scripts/run_ii42_m307_posting_surface_dataset.sh" \
            "${DATASET}" "${DATASET_ROOT}" "${shard_output}"

        docker run --rm --ipc=host \
            -e OUT="${shard_output}" \
            -e EVAL_OUT="${shard_eval}" \
            -v "${WORK_ROOT}:${WORK_ROOT}" \
            -w "${REPO_ROOT}" \
            nvcr.io/nvidia/pytorch:26.03-py3 \
            bash -lc \
            'export PYTHONPATH=scripts; python3 \
                scripts/research_sae_m310_latent_bm25_canary.py \
                --surface-root "${OUT}" \
                --output-json "${EVAL_OUT}" \
                --strict'

        if [[ "${KEEP_SURFACES}" != "1" ]]; then
            rm -f "${shard_output}/posting_surface.jsonl"
        fi
        if [[ "${CLEAN_BM25_SHARDS}" == "1" ]]; then
            rm -f "${bm25_cache}" "${bm25_cache}.meta.json"
        fi
        echo "[m310b_sharded_gate] shard=${shard}/${shard_count} done $(date -Is)"
    }

    for ((shard = 0; shard < shard_count; shard += 1)); do
        shard_name="$(printf 'shard_%04d' "${shard}")"
        eval_files+=("${EVAL_ROOT}/${shard_name}.m310_eval.json")
    done

    # The first shard warms the dataset-level SAE posting and DF caches. Once
    # those are present, the remaining shard jobs can safely fan out.
    if [[ "${shard_count}" -gt 0 ]]; then
        run_shard 0
    fi

    active_jobs=0
    for ((shard = 1; shard < shard_count; shard += 1)); do
        run_shard "${shard}" &
        active_jobs=$((active_jobs + 1))
        if [[ "${active_jobs}" -ge "${SHARD_PARALLELISM}" ]]; then
            wait -n
            active_jobs=$((active_jobs - 1))
        fi
    done
    while [[ "${active_jobs}" -gt 0 ]]; do
        wait -n
        active_jobs=$((active_jobs - 1))
    done

    merge_args=()
    for eval_file in "${eval_files[@]}"; do
        test -s "${eval_file}"
        merge_args+=(--input-json "${eval_file}")
    done
    python3 "${REPO_ROOT}/scripts/research_sae_m310_merge_shard_evals.py" \
        "${merge_args[@]}" \
        --dataset "${DATASET}" \
        --output-json "${FINAL_ROOT}/m310_eval.json" \
        --strict

    if [[ "${CLEAN_CACHES}" == "1" ]]; then
        rm -rf "${CACHE_ROOT}"
    fi
    ended="$(date +%s)"
    echo "[m310b_sharded_gate] done $(date -Is) seconds=$((ended - started))"
} 2>&1 | tee "${LOG_PATH}"
