#!/usr/bin/env bash

set -euo pipefail

SESSION="${SESSION:-mteb_eng_v2_m310_surface_eval}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-m310b-b5-step1500-m310surface-v1}"
LOG_PATH="${LOG_PATH:-/home/huoju/leask/logs/mteb_eng_v2_m310b_b5_step1500_m310surface_v1.log}"
CHECKPOINT="${CHECKPOINT:-/home/huoju/leask/runs/ii42-q2-stageb-checkpoints-for-m310b-v1/b5_step1500.pt}"
SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
WORK_ROOT="${WORK_ROOT:-/home/huoju}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"

CANDIDATE_K="${CANDIDATE_K:-300}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
ENCODE_BATCH_SIZE="${ENCODE_BATCH_SIZE:-4096}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-64}"
ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K:-96}"
ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K:-64}"
DOC_ID_ALIAS_MODE="${DOC_ID_ALIAS_MODE:-materialized}"
LATENT_WEIGHT="${LATENT_WEIGHT:-0.35}"
LATENT_QUERY_K3="${LATENT_QUERY_K3:-8.0}"
DEVICE="${DEVICE:-cuda}"
DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
TOP_K="${TOP_K:-300}"
SKIP_EXISTING_SURFACE="${SKIP_EXISTING_SURFACE:-1}"

TASKS_DEFAULT=(
  ArguAna
  CQADupstackGamingRetrieval
  CQADupstackUnixRetrieval
  ClimateFEVERHardNegatives
  FEVERHardNegatives
  FiQA2018
  HotpotQAHardNegatives
  SCIDOCS
  TRECCOVID
  Touche2020Retrieval.v3
)

if [[ "$#" -gt 0 ]]; then
  TASKS=("$@")
else
  TASKS=("${TASKS_DEFAULT[@]}")
fi

mkdir -p "$(dirname "${LOG_PATH}")" "${RUN_ROOT}"

TASKS_JOINED="$(printf '%s\n' "${TASKS[@]}")"

tmux new-session -d -s "${SESSION}" \
  env \
    RUN_ROOT="${RUN_ROOT}" \
    LOG_PATH="${LOG_PATH}" \
    CHECKPOINT="${CHECKPOINT}" \
    SHARED_ROOT="${SHARED_ROOT}" \
    WORK_ROOT="${WORK_ROOT}" \
    REPO_ROOT="${REPO_ROOT}" \
    DIFFSAE_ROOT="${DIFFSAE_ROOT}" \
    CANDIDATE_K="${CANDIDATE_K}" \
    DOC_BATCH_SIZE="${DOC_BATCH_SIZE}" \
    ENCODE_BATCH_SIZE="${ENCODE_BATCH_SIZE}" \
    DOC_ACTIVE_K="${DOC_ACTIVE_K}" \
    QUERY_ACTIVE_K="${QUERY_ACTIVE_K}" \
    ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K}" \
    ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K}" \
    DOC_ID_ALIAS_MODE="${DOC_ID_ALIAS_MODE}" \
    LATENT_WEIGHT="${LATENT_WEIGHT}" \
    LATENT_QUERY_K3="${LATENT_QUERY_K3}" \
    DEVICE="${DEVICE}" \
    DOCKER_IMAGE="${DOCKER_IMAGE}" \
    TOP_K="${TOP_K}" \
    SKIP_EXISTING_SURFACE="${SKIP_EXISTING_SURFACE}" \
    TASKS_JOINED="${TASKS_JOINED}" \
    bash -lc '
set -euo pipefail
cd "${REPO_ROOT}"
mkdir -p "$(dirname "${LOG_PATH}")" "${RUN_ROOT}/tasks" "${RUN_ROOT}/_report" "${RUN_ROOT}/_posting_cache"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "== $(date -Is) M310 surface MTEB eval start =="
echo "run_root=${RUN_ROOT}"
echo "checkpoint=${CHECKPOINT}"
echo "shared_root=${SHARED_ROOT}"
echo "candidate_k=${CANDIDATE_K}"
echo "doc_active_k=${DOC_ACTIVE_K} query_active_k=${QUERY_ACTIVE_K}"
echo "encode_doc_feature_k=${ENCODE_DOC_FEATURE_K} encode_query_feature_k=${ENCODE_QUERY_FEATURE_K}"
echo "doc_id_alias_mode=${DOC_ID_ALIAS_MODE}"
echo "latent_weight=${LATENT_WEIGHT} latent_query_k3=${LATENT_QUERY_K3}"
echo "device=${DEVICE}"
echo "skip_existing_surface=${SKIP_EXISTING_SURFACE}"
echo "tasks:"
printf "%s\n" "${TASKS_JOINED}"

test -f "${CHECKPOINT}"
test -d "${SHARED_ROOT}"

while IFS= read -r task; do
  if [[ -z "${task}" ]]; then
    continue
  fi
  dataset_root="${SHARED_ROOT}/${task}"
  output_root="${RUN_ROOT}/tasks/${task}/cache_hit"
  cache_prefix="$(printf "%s" "${task}" | tr -c "A-Za-z0-9_" "_")"
  mkdir -p "${RUN_ROOT}/tasks/${task}"
  if [[ "${SKIP_EXISTING_SURFACE}" = "1" \
      && -s "${output_root}/posting_surface.jsonl" \
      && -s "${output_root}/posting_surface_summary.json" ]]; then
    echo "== $(date -Is) skip existing ${task} =="
    continue
  fi
  echo "== $(date -Is) build ${task} =="
  test -f "${dataset_root}/documents.jsonl"
  test -f "${dataset_root}/queries.jsonl"
  test -f "${dataset_root}/quality_qrels.json"
  CHECKPOINT="${CHECKPOINT}" \
  DOC_ID_ALIAS_MODE="${DOC_ID_ALIAS_MODE}" \
  QRELS_PATH="${dataset_root}/quality_qrels.json" \
  CANDIDATE_K="${CANDIDATE_K}" \
  BM25_CANDIDATE_K="${CANDIDATE_K}" \
  SAE_CANDIDATE_K="${CANDIDATE_K}" \
  LATENT_CANDIDATE_K="${CANDIDATE_K}" \
  LATENT_FUSED_CANDIDATE_K="${CANDIDATE_K}" \
  LATENT_WEIGHT="${LATENT_WEIGHT}" \
  LATENT_QUERY_K3="${LATENT_QUERY_K3}" \
  BM25_POSTING_CACHE="${RUN_ROOT}/_posting_cache/${cache_prefix}_bm25.pkl" \
  SAE_DF_CACHE="${RUN_ROOT}/_posting_cache/${cache_prefix}_sae_df.json" \
  SAE_POSTING_CACHE="${RUN_ROOT}/_posting_cache/${cache_prefix}_sae_postings.pkl" \
  NO_FORCE_POSITIVES=1 \
  DOC_BATCH_SIZE="${DOC_BATCH_SIZE}" \
  ENCODE_BATCH_SIZE="${ENCODE_BATCH_SIZE}" \
  DOC_ACTIVE_K="${DOC_ACTIVE_K}" \
  QUERY_ACTIVE_K="${QUERY_ACTIVE_K}" \
  ENCODE_DOC_FEATURE_K="${ENCODE_DOC_FEATURE_K}" \
  ENCODE_QUERY_FEATURE_K="${ENCODE_QUERY_FEATURE_K}" \
  DEVICE="${DEVICE}" \
  DOCKER_IMAGE="${DOCKER_IMAGE}" \
  WORK_ROOT="${WORK_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  DIFFSAE_ROOT="${DIFFSAE_ROOT}" \
  "${REPO_ROOT}/scripts/run_ii42_m307_posting_surface_dataset.sh" \
    "${task}" \
    "${dataset_root}" \
    "${output_root}"
  echo "== $(date -Is) done ${task} =="
done <<< "${TASKS_JOINED}"

echo "== $(date -Is) score MTEB graded qrels =="
PYTHONPATH="${REPO_ROOT}/scripts" python3 \
  "${REPO_ROOT}/scripts/research_sae_mteb_m310_surface_eval.py" \
  --surface-root "${RUN_ROOT}/tasks" \
  --qrels-root "${SHARED_ROOT}" \
  --checkpoint "${CHECKPOINT}" \
  --output-json "${RUN_ROOT}/_report/mteb_m310_surface_scores.json" \
  --output-md "${RUN_ROOT}/_report/mteb_m310_surface_scores.md" \
  --top-k "${TOP_K}" \
  --tasks ${TASKS_JOINED}

echo "== $(date -Is) M310 surface MTEB eval complete =="
echo "report=${RUN_ROOT}/_report/mteb_m310_surface_scores.md"
'

echo "Started tmux session: ${SESSION}"
echo "Run root: ${RUN_ROOT}"
echo "Log: ${LOG_PATH}"
