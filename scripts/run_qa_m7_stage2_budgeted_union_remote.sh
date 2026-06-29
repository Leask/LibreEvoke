#!/usr/bin/env bash
set -Eeuo pipefail

# Build and audit Qa M7 Stage2 budgeted union candidate roots.
# Eval/precompute only. Does not train and does not touch checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
RANKINGS_ROOT="${RANKINGS_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-full-corpus-union-audit-v1}"
QA_HELDOUT_ROOT="${QA_HELDOUT_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data/qa_heldout_fullcorpus_proxy_v2}"
MIX_DEV_FULL_OLD_ROOT="${MIX_DEV_FULL_OLD_ROOT:-${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1/data/full_old_plus_new/dev}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-budgeted-union-v1}"

SESSION="${SESSION:-ii42_qa_m7_stage2_budgeted_union_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

BUDGETS="${BUDGETS:-200,400,800}"
PREFIX_KS="${PREFIX_KS:-20,50,100,200,400,800}"
ANCHOR_KEEP="${ANCHOR_KEEP:-100}"
SOURCE_POOL_K="${SOURCE_POOL_K:-1000}"
RRF_K="${RRF_K:-60}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/budgeted_union_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/budgeted_union_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_m7_budgeted_union.py" \
  "${QA_HELDOUT_ROOT}/documents.jsonl" \
  "${QA_HELDOUT_ROOT}/queries.jsonl" \
  "${QA_HELDOUT_ROOT}/quality_qrels.json" \
  "${MIX_DEV_FULL_OLD_ROOT}/documents.jsonl" \
  "${MIX_DEV_FULL_OLD_ROOT}/queries.jsonl" \
  "${MIX_DEV_FULL_OLD_ROOT}/quality_qrels.json" \
  "${RANKINGS_ROOT}/rankings/qa_heldout/m6e/m110_full_corpus_rankings.jsonl" \
  "${RANKINGS_ROOT}/rankings/qa_heldout/m7f/m110_full_corpus_rankings.jsonl" \
  "${RANKINGS_ROOT}/rankings/qa_heldout/m7i/m110_full_corpus_rankings.jsonl" \
  "${RANKINGS_ROOT}/rankings/mix_dev_fullold/m6e/m110_full_corpus_rankings.jsonl" \
  "${RANKINGS_ROOT}/rankings/mix_dev_fullold/m7f/m110_full_corpus_rankings.jsonl" \
  "${RANKINGS_ROOT}/rankings/mix_dev_fullold/m7i/m110_full_corpus_rankings.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  RUNS_ROOT="${RUNS_ROOT}" \
  RANKINGS_ROOT="${RANKINGS_ROOT}" \
  QA_HELDOUT_ROOT="${QA_HELDOUT_ROOT}" \
  MIX_DEV_FULL_OLD_ROOT="${MIX_DEV_FULL_OLD_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  BUDGETS="${BUDGETS}" \
  PREFIX_KS="${PREFIX_KS}" \
  ANCHOR_KEEP="${ANCHOR_KEEP}" \
  SOURCE_POOL_K="${SOURCE_POOL_K}" \
  RRF_K="${RRF_K}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7 Stage2 budgeted union start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "rankings_root=${RANKINGS_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "budgets=${BUDGETS}"
echo "prefix_ks=${PREFIX_KS}"
echo "anchor_keep=${ANCHOR_KEEP}"
echo "source_pool_k=${SOURCE_POOL_K}"
echo "rrf_k=${RRF_K}"

python3 "${REPO_ROOT}/scripts/research_sae_qa_m7_budgeted_union.py" \
  --output-root "${OUTPUT_ROOT}" \
  --source sae \
  --anchor-profile m6e \
  --budgets "${BUDGETS}" \
  --prefix-ks "${PREFIX_KS}" \
  --anchor-keep "${ANCHOR_KEEP}" \
  --source-pool-k "${SOURCE_POOL_K}" \
  --rrf-k "${RRF_K}" \
  --surface-root "qa_heldout:${QA_HELDOUT_ROOT}" \
  --surface-root "mix_dev_fullold:${MIX_DEV_FULL_OLD_ROOT}" \
  --ranking "m6e:qa_heldout:${RANKINGS_ROOT}/rankings/qa_heldout/m6e/m110_full_corpus_rankings.jsonl" \
  --ranking "m7f:qa_heldout:${RANKINGS_ROOT}/rankings/qa_heldout/m7f/m110_full_corpus_rankings.jsonl" \
  --ranking "m7i:qa_heldout:${RANKINGS_ROOT}/rankings/qa_heldout/m7i/m110_full_corpus_rankings.jsonl" \
  --ranking "m6e:mix_dev_fullold:${RANKINGS_ROOT}/rankings/mix_dev_fullold/m6e/m110_full_corpus_rankings.jsonl" \
  --ranking "m7f:mix_dev_fullold:${RANKINGS_ROOT}/rankings/mix_dev_fullold/m7f/m110_full_corpus_rankings.jsonl" \
  --ranking "m7i:mix_dev_fullold:${RANKINGS_ROOT}/rankings/mix_dev_fullold/m7i/m110_full_corpus_rankings.jsonl"

echo "summary=${OUTPUT_ROOT}/budgeted_union_summary.json"
echo "report=${OUTPUT_ROOT}/budgeted_union_summary.md"
echo "==== QA M7 Stage2 budgeted union done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' RUNS_ROOT='${RUNS_ROOT}' \
RANKINGS_ROOT='${RANKINGS_ROOT}' QA_HELDOUT_ROOT='${QA_HELDOUT_ROOT}' \
MIX_DEV_FULL_OLD_ROOT='${MIX_DEV_FULL_OLD_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' \
SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' BUDGETS='${BUDGETS}' PREFIX_KS='${PREFIX_KS}' \
ANCHOR_KEEP='${ANCHOR_KEEP}' SOURCE_POOL_K='${SOURCE_POOL_K}' RRF_K='${RRF_K}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
