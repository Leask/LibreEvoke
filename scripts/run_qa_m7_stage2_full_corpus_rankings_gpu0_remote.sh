#!/usr/bin/env bash
set -Eeuo pipefail

# Qa M7 Stage2 no-training full-corpus ranking generation and union audit.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
M1B_DATA_ROOT="${M1B_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1}"

M6E_CHECKPOINT="${M6E_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
M7F_CHECKPOINT="${M7F_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1/bm25sae_stagea_step5000.pt}"
M7I_CHECKPOINT="${M7I_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt}"

QA_HELDOUT_ROOT="${QA_HELDOUT_ROOT:-${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2}"
MIX_DEV_ROOT="${MIX_DEV_ROOT:-${M1B_DATA_ROOT}/data/full_old_plus_new/dev}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-full-corpus-union-audit-v1}"

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
SESSION="${SESSION:-ii42_qa_m7_stage2_full_corpus_union_audit_gpu0_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

TOP_K="${TOP_K:-1000}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-192}"
DOC_FEATURE_K="${DOC_FEATURE_K:-384}"
MAX_DF_RATIO="${MAX_DF_RATIO:-1.0}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE:-2048}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE:-64}"
SPARSE_SEARCH_BATCH_SIZE="${SPARSE_SEARCH_BATCH_SIZE:-256}"
SPARSE_INDEX_BACKEND="${SPARSE_INDEX_BACKEND:-auto}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_m7_full_corpus_sae_rankings.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_m7_rankings_audit.py" \
  "${M6E_CHECKPOINT}" \
  "${M7F_CHECKPOINT}" \
  "${M7I_CHECKPOINT}" \
  "${QA_HELDOUT_ROOT}/documents.jsonl" \
  "${QA_HELDOUT_ROOT}/queries.jsonl" \
  "${QA_HELDOUT_ROOT}/quality_qrels.json" \
  "${QA_HELDOUT_ROOT}/candidate_rows.jsonl" \
  "${MIX_DEV_ROOT}/documents.jsonl" \
  "${MIX_DEV_ROOT}/queries.jsonl" \
  "${MIX_DEV_ROOT}/quality_qrels.json" \
  "${MIX_DEV_ROOT}/candidate_rows.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  DIFFSAE_DIR="${DIFFSAE_DIR}" \
  RUNS_ROOT="${RUNS_ROOT}" \
  QA_HELDOUT_ROOT="${QA_HELDOUT_ROOT}" \
  MIX_DEV_ROOT="${MIX_DEV_ROOT}" \
  M6E_CHECKPOINT="${M6E_CHECKPOINT}" \
  M7F_CHECKPOINT="${M7F_CHECKPOINT}" \
  M7I_CHECKPOINT="${M7I_CHECKPOINT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  IMAGE="${IMAGE}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  TOP_K="${TOP_K}" \
  QUERY_FEATURE_K="${QUERY_FEATURE_K}" \
  DOC_FEATURE_K="${DOC_FEATURE_K}" \
  MAX_DF_RATIO="${MAX_DF_RATIO}" \
  EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE}" \
  EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE}" \
  SPARSE_SEARCH_BATCH_SIZE="${SPARSE_SEARCH_BATCH_SIZE}" \
  SPARSE_INDEX_BACKEND="${SPARSE_INDEX_BACKEND}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7 Stage2 full-corpus union audit start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "top_k=${TOP_K}"
echo "qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}/rankings" "${OUTPUT_ROOT}/bm25_cache" "${OUTPUT_ROOT}/audit"
cat >"${OUTPUT_ROOT}/STAGE2_DO_NOT_DELETE.md" <<EOF
# QA M7 Stage2 Full-Corpus Union Audit

This is a no-training audit for M6E/M7F/M7I candidate-pool coverage.
Do not delete while Qa M7 Stage2 reports reference it.

Profiles:
- m6e: ${M6E_CHECKPOINT}
- m7f: ${M7F_CHECKPOINT}
- m7i: ${M7I_CHECKPOINT}

Surfaces:
- qa_heldout: ${QA_HELDOUT_ROOT}
- mix_dev_fullold: ${MIX_DEV_ROOT}
EOF

run_eval() {
  local profile="$1"
  local checkpoint="$2"
  local surface="$3"
  local corpus_root="$4"
  local output_dir="${OUTPUT_ROOT}/rankings/${surface}/${profile}"
  local eval_json="${output_dir}/m110_full_corpus_index_eval.json"
  local rankings_jsonl="${output_dir}/m110_full_corpus_rankings.jsonl"
  if [[ -s "${eval_json}" && -s "${rankings_jsonl}" && "${FORCE}" != "1" ]]; then
    echo "skip existing profile=${profile} surface=${surface}"
    return
  fi

  mkdir -p "${output_dir}"
  local container="${SESSION}_${surface}_${profile}"
  container="${container//[^A-Za-z0-9_]/_}"
  docker rm -f "${container}" >/dev/null 2>&1 || true
  docker run --rm \
    --name "${container}" \
    --gpus "device=0" \
    --shm-size 8g \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_DIR}/src" \
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
    -v "${REPO_ROOT}:${REPO_ROOT}" \
    -v "${DIFFSAE_DIR}:${DIFFSAE_DIR}" \
    -w "${REPO_ROOT}" \
    "${IMAGE}" \
    python3 scripts/research_sae_qa_m7_full_corpus_sae_rankings.py \
      --corpus-root "${corpus_root}" \
      --checkpoint "${checkpoint}" \
      --output-dir "${output_dir}" \
      --top-k "${TOP_K}" \
      --write-rankings \
      --doc-active-k "${DOC_FEATURE_K}" \
      --query-active-k "${QUERY_FEATURE_K}" \
      --encode-doc-feature-k "${DOC_FEATURE_K}" \
      --encode-query-feature-k "${QUERY_FEATURE_K}" \
      --max-df-ratio "${MAX_DF_RATIO}" \
      --query-batch-size "${EVAL_QUERY_BATCH_SIZE}" \
      --doc-batch-size "${EVAL_DOC_BATCH_SIZE}" \
      --sparse-search-batch-size "${SPARSE_SEARCH_BATCH_SIZE}" \
      --sparse-index-backend "${SPARSE_INDEX_BACKEND}" \
      --device cuda
}

PROFILES=(
  "m6e|${M6E_CHECKPOINT}"
  "m7f|${M7F_CHECKPOINT}"
  "m7i|${M7I_CHECKPOINT}"
)
SURFACES=(
  "qa_heldout|${QA_HELDOUT_ROOT}"
  "mix_dev_fullold|${MIX_DEV_ROOT}"
)

for surface_spec in "${SURFACES[@]}"; do
  IFS='|' read -r surface corpus_root <<<"${surface_spec}"
  for profile_spec in "${PROFILES[@]}"; do
    IFS='|' read -r profile checkpoint <<<"${profile_spec}"
    echo "eval profile=${profile} surface=${surface} checkpoint=${checkpoint}"
    run_eval "${profile}" "${checkpoint}" "${surface}" "${corpus_root}"
  done
done

python3 "${REPO_ROOT}/scripts/research_sae_qa_m7_rankings_audit.py" \
  --output-dir "${OUTPUT_ROOT}/audit" \
  --source sae \
  --anchor-profile m6e \
  --ks "20,50,100,200,500,1000" \
  --surface-root "qa_heldout:${QA_HELDOUT_ROOT}" \
  --surface-root "mix_dev_fullold:${MIX_DEV_ROOT}" \
  --ranking "m6e:qa_heldout:${OUTPUT_ROOT}/rankings/qa_heldout/m6e/m110_full_corpus_rankings.jsonl" \
  --ranking "m7f:qa_heldout:${OUTPUT_ROOT}/rankings/qa_heldout/m7f/m110_full_corpus_rankings.jsonl" \
  --ranking "m7i:qa_heldout:${OUTPUT_ROOT}/rankings/qa_heldout/m7i/m110_full_corpus_rankings.jsonl" \
  --ranking "m6e:mix_dev_fullold:${OUTPUT_ROOT}/rankings/mix_dev_fullold/m6e/m110_full_corpus_rankings.jsonl" \
  --ranking "m7f:mix_dev_fullold:${OUTPUT_ROOT}/rankings/mix_dev_fullold/m7f/m110_full_corpus_rankings.jsonl" \
  --ranking "m7i:mix_dev_fullold:${OUTPUT_ROOT}/rankings/mix_dev_fullold/m7i/m110_full_corpus_rankings.jsonl"

echo "summary=${OUTPUT_ROOT}/audit/qa_m7_stage2_union_audit_summary.json"
echo "report=${OUTPUT_ROOT}/audit/qa_m7_stage2_union_audit.md"
echo "==== QA M7 Stage2 full-corpus union audit done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
RUNS_ROOT='${RUNS_ROOT}' QA_HELDOUT_ROOT='${QA_HELDOUT_ROOT}' MIX_DEV_ROOT='${MIX_DEV_ROOT}' \
M6E_CHECKPOINT='${M6E_CHECKPOINT}' M7F_CHECKPOINT='${M7F_CHECKPOINT}' M7I_CHECKPOINT='${M7I_CHECKPOINT}' \
OUTPUT_ROOT='${OUTPUT_ROOT}' IMAGE='${IMAGE}' SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' \
TOP_K='${TOP_K}' QUERY_FEATURE_K='${QUERY_FEATURE_K}' DOC_FEATURE_K='${DOC_FEATURE_K}' \
MAX_DF_RATIO='${MAX_DF_RATIO}' EVAL_DOC_BATCH_SIZE='${EVAL_DOC_BATCH_SIZE}' \
EVAL_QUERY_BATCH_SIZE='${EVAL_QUERY_BATCH_SIZE}' SPARSE_SEARCH_BATCH_SIZE='${SPARSE_SEARCH_BATCH_SIZE}' \
SPARSE_INDEX_BACKEND='${SPARSE_INDEX_BACKEND}' FORCE='${FORCE}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
