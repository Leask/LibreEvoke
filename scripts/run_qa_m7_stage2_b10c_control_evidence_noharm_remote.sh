#!/usr/bin/env bash
set -Eeuo pipefail

# QA M7 Stage2 B10c control-set evidence/no-harm audit.
# Eval/audit only. Does not train and does not touch checkpoints.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
BUDGETED_ROOT="${BUDGETED_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-budgeted-union-v1}"
B9_ROOT="${B9_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b9-transition-audit-v1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-stage2-b10c-control-evidence-noharm-v1}"

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
M6E_CHECKPOINT="${M6E_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"
M7F_CHECKPOINT="${M7F_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m7f-anchor-union-q192d384-fromzero-b10000-v1/bm25sae_stagea_step5000.pt}"
M7I_CHECKPOINT="${M7I_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m7i-familyguard-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt}"

SESSION="${SESSION:-ii42_qa_m7_stage2_b10c_control_evidence_noharm_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

B9_QUERY_TRANSITION_TABLE="${B9_QUERY_TRANSITION_TABLE:-${B9_ROOT}/b9_query_transition_table.tsv}"
INCLUDE_HEADROOM="${INCLUDE_HEADROOM:-1}"
MAX_HIT_CONTROL_PER_SURFACE="${MAX_HIT_CONTROL_PER_SURFACE:-400}"
MAX_BOUNDARY_HIT_PER_SURFACE="${MAX_BOUNDARY_HIT_PER_SURFACE:-0}"
MAX_NEAR_MISS_PER_SURFACE="${MAX_NEAR_MISS_PER_SURFACE:-0}"
MAX_CANDIDATES_PER_QUERY="${MAX_CANDIDATES_PER_QUERY:-800}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-192}"
DOC_FEATURE_K="${DOC_FEATURE_K:-384}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-256}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
EXAMPLE_LIMIT="${EXAMPLE_LIMIT:-80}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/b10c_control_evidence_noharm_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/b10c_control_evidence_noharm_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_m7_b10c_control_evidence_noharm.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${DIFFSAE_DIR}/src/diffsae/__init__.py" \
  "${B9_QUERY_TRANSITION_TABLE}" \
  "${M6E_CHECKPOINT}" \
  "${M7F_CHECKPOINT}" \
  "${M7I_CHECKPOINT}" \
  "${BUDGETED_ROOT}/candidate_roots/qa_heldout/B800/candidate_rows.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/qa_heldout/B800/documents.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/qa_heldout/B800/queries.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B800/candidate_rows.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B800/documents.jsonl" \
  "${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B800/queries.jsonl"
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
  BUDGETED_ROOT="${BUDGETED_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  IMAGE="${IMAGE}" \
  M6E_CHECKPOINT="${M6E_CHECKPOINT}" \
  M7F_CHECKPOINT="${M7F_CHECKPOINT}" \
  M7I_CHECKPOINT="${M7I_CHECKPOINT}" \
  B9_QUERY_TRANSITION_TABLE="${B9_QUERY_TRANSITION_TABLE}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  INCLUDE_HEADROOM="${INCLUDE_HEADROOM}" \
  MAX_HIT_CONTROL_PER_SURFACE="${MAX_HIT_CONTROL_PER_SURFACE}" \
  MAX_BOUNDARY_HIT_PER_SURFACE="${MAX_BOUNDARY_HIT_PER_SURFACE}" \
  MAX_NEAR_MISS_PER_SURFACE="${MAX_NEAR_MISS_PER_SURFACE}" \
  MAX_CANDIDATES_PER_QUERY="${MAX_CANDIDATES_PER_QUERY}" \
  QUERY_FEATURE_K="${QUERY_FEATURE_K}" \
  DOC_FEATURE_K="${DOC_FEATURE_K}" \
  QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE}" \
  DOC_BATCH_SIZE="${DOC_BATCH_SIZE}" \
  EXAMPLE_LIMIT="${EXAMPLE_LIMIT}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7 Stage2 B10c control evidence/no-harm audit start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "budgeted_root=${BUDGETED_ROOT}"
echo "b9_query_transition_table=${B9_QUERY_TRANSITION_TABLE}"
echo "output_root=${OUTPUT_ROOT}"
echo "include_headroom=${INCLUDE_HEADROOM}"
echo "max_hit_control_per_surface=${MAX_HIT_CONTROL_PER_SURFACE}"
echo "max_boundary_hit_per_surface=${MAX_BOUNDARY_HIT_PER_SURFACE}"
echo "max_near_miss_per_surface=${MAX_NEAR_MISS_PER_SURFACE}"
echo "max_candidates_per_query=${MAX_CANDIDATES_PER_QUERY}"
echo "qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}"
cat >"${OUTPUT_ROOT}/B10C_DO_NOT_DELETE.md" <<EOF
# QA M7 Stage2 B10c Control Evidence / No-Harm Audit

This is an eval/audit-only sparse atom interaction feature run over B9
headroom and RRF-hit control queries. It is not training output.
EOF

container="${SESSION}"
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
  python3 scripts/research_sae_qa_m7_b10c_control_evidence_noharm.py \
    --b9-query-transition-table "${B9_QUERY_TRANSITION_TABLE}" \
    --output-dir "${OUTPUT_ROOT}" \
    --candidate-root "qa_heldout:B800:${BUDGETED_ROOT}/candidate_roots/qa_heldout/B800" \
    --candidate-root "mix_dev_fullold:B800:${BUDGETED_ROOT}/candidate_roots/mix_dev_fullold/B800" \
    --checkpoint "m6e:${M6E_CHECKPOINT}" \
    --checkpoint "m7f:${M7F_CHECKPOINT}" \
    --checkpoint "m7i:${M7I_CHECKPOINT}" \
    "$([[ "${INCLUDE_HEADROOM}" == "1" ]] && echo "--include-headroom" || echo "--no-include-headroom")" \
    --max-hit-control-per-surface "${MAX_HIT_CONTROL_PER_SURFACE}" \
    --max-boundary-hit-per-surface "${MAX_BOUNDARY_HIT_PER_SURFACE}" \
    --max-near-miss-per-surface "${MAX_NEAR_MISS_PER_SURFACE}" \
    --max-candidates-per-query "${MAX_CANDIDATES_PER_QUERY}" \
    --encode-query-feature-k "${QUERY_FEATURE_K}" \
    --encode-doc-feature-k "${DOC_FEATURE_K}" \
    --query-batch-size "${QUERY_BATCH_SIZE}" \
    --doc-batch-size "${DOC_BATCH_SIZE}" \
    --example-limit "${EXAMPLE_LIMIT}" \
    --device cuda

echo "summary=${OUTPUT_ROOT}/b10c_control_evidence_noharm_summary.json"
echo "report=${OUTPUT_ROOT}/b10c_control_evidence_noharm_summary.md"
echo "==== QA M7 Stage2 B10c control evidence/no-harm audit done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
BUDGETED_ROOT='${BUDGETED_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' IMAGE='${IMAGE}' \
M6E_CHECKPOINT='${M6E_CHECKPOINT}' M7F_CHECKPOINT='${M7F_CHECKPOINT}' M7I_CHECKPOINT='${M7I_CHECKPOINT}' \
B9_QUERY_TRANSITION_TABLE='${B9_QUERY_TRANSITION_TABLE}' SESSION='${SESSION}' LOG_PATH='${LOG_PATH}' \
INCLUDE_HEADROOM='${INCLUDE_HEADROOM}' MAX_HIT_CONTROL_PER_SURFACE='${MAX_HIT_CONTROL_PER_SURFACE}' \
MAX_BOUNDARY_HIT_PER_SURFACE='${MAX_BOUNDARY_HIT_PER_SURFACE}' MAX_NEAR_MISS_PER_SURFACE='${MAX_NEAR_MISS_PER_SURFACE}' \
MAX_CANDIDATES_PER_QUERY='${MAX_CANDIDATES_PER_QUERY}' \
QUERY_FEATURE_K='${QUERY_FEATURE_K}' DOC_FEATURE_K='${DOC_FEATURE_K}' QUERY_BATCH_SIZE='${QUERY_BATCH_SIZE}' \
DOC_BATCH_SIZE='${DOC_BATCH_SIZE}' EXAMPLE_LIMIT='${EXAMPLE_LIMIT}' FORCE='${FORCE}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
