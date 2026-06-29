#!/usr/bin/env bash
set -Eeuo pipefail

# M7-0 broad validation for frozen M6E checkpoints.
# Eval-only, GPU0. Compares previous M5B recall-best with M6E step4000 and
# M6E step10000 across leakage-safe validation roots.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m7-0-broad-validation-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

SESSION="${SESSION:-ii42_qa_m7_0_broad_validation_gpu0_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/broad_validation_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/broad_validation_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

CHECK_INPUTS=(
  "${REPO_ROOT}/scripts/research_sae_q2_eval_checkpoint_groups.py"
  "${REPO_ROOT}/scripts/research_sae_qa_broad_validation_report.py"
  "${RUNS_ROOT}/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1/bm25sae_stagea_step9000.pt"
  "${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt"
  "${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt"
)

ROOT_SPECS=(
  "qa_gate_heldout|${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data/qa_heldout_fullcorpus_proxy_v2|family:|160"
  "qa_gate_mix_dev_fullold|${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1/data/full_old_plus_new/dev|family:|160"
  "m2_large_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/dev|family:|160"
  "m2_source_doc_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/combined/data/qa_dev_m2_large_source_doc|family:|160"
  "m2_arguana_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/arguana/dev|family:|160"
  "m2_climate_fever_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/climate-fever/dev|family:|160"
  "m2_cqadupstack_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/cqadupstack/dev|family:|160"
  "m2_nq_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/nq/dev|family:|160"
  "m2_scidocs_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/scidocs/dev|family:|160"
  "m2_trec_covid_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/trec-covid/dev|family:|160"
  "p2a_r1_1_dev|${RUNS_ROOT}/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/data/r1_1/dev|family:|160"
  "p2a_cqadupstack_dev|${RUNS_ROOT}/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/candidate_roots/cqadupstack/dev||100"
  "p2a_scidocs_dev|${RUNS_ROOT}/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/candidate_roots/scidocs/dev||100"
  "p2a_trec_covid_dev|${RUNS_ROOT}/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/candidate_roots/trec-covid/dev||100"
)

for path in "${CHECK_INPUTS[@]}"; do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

for spec in "${ROOT_SPECS[@]}"; do
  IFS='|' read -r _label root _include_filter _candidate_k <<<"${spec}"
  for name in candidate_rows.jsonl documents.jsonl queries.jsonl quality_qrels.json; do
    if ! ssh "${REMOTE_HOST}" "test -s '${root}/${name}'"; then
      echo "missing remote root sidecar: ${root}/${name}" >&2
      exit 1
    fi
  done
done

ssh "${REMOTE_HOST}" \
  REMOTE_ROOT="${REMOTE_ROOT}" \
  REPO_ROOT="${REPO_ROOT}" \
  DIFFSAE_DIR="${DIFFSAE_DIR}" \
  RUNS_ROOT="${RUNS_ROOT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  IMAGE="${IMAGE}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA M7-0 broad validation start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${OUTPUT_ROOT}/evals"
cat >"${OUTPUT_ROOT}/BROAD_VALIDATION_DO_NOT_DELETE.md" <<EOF
# QA M7-0 Broad Validation

This directory contains eval outputs for M7-0 broad validation of M6E
checkpoints. Do not delete while M7 reports or promotion decisions reference
these files.
EOF

CHECKPOINT_SPECS=(
  "m5b_step9000|${RUNS_ROOT}/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1/bm25sae_stagea_step9000.pt"
  "m6e_step4000|${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt"
  "m6e_step10000|${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step10000.pt"
)

ROOT_SPECS=(
  "qa_gate_heldout|${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data/qa_heldout_fullcorpus_proxy_v2|family:|160"
  "qa_gate_mix_dev_fullold|${RUNS_ROOT}/ii42-qa-medium-mixed-fromzero-m1b-fullold-v1/data/full_old_plus_new/dev|family:|160"
  "m2_large_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/data/m2_large/dev|family:|160"
  "m2_source_doc_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/combined/data/qa_dev_m2_large_source_doc|family:|160"
  "m2_arguana_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/arguana/dev|family:|160"
  "m2_climate_fever_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/climate-fever/dev|family:|160"
  "m2_cqadupstack_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/cqadupstack/dev|family:|160"
  "m2_nq_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/nq/dev|family:|160"
  "m2_scidocs_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/scidocs/dev|family:|160"
  "m2_trec_covid_dev|${RUNS_ROOT}/ii42-qa-m2-large-hit-oriented-v1/candidate_roots/trec-covid/dev|family:|160"
  "p2a_r1_1_dev|${RUNS_ROOT}/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/data/r1_1/dev|family:|160"
  "p2a_cqadupstack_dev|${RUNS_ROOT}/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/candidate_roots/cqadupstack/dev||100"
  "p2a_scidocs_dev|${RUNS_ROOT}/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/candidate_roots/scidocs/dev||100"
  "p2a_trec_covid_dev|${RUNS_ROOT}/ii42-qa-p2a-quick-leakage-safe-missing-family-build-v1/candidate_roots/trec-covid/dev||100"
)


run_eval() {
  local ckpt_label="$1"
  local checkpoint="$2"
  local root_label="$3"
  local candidate_root="$4"
  local include_filter="$5"
  local candidate_k="$6"
  local output="${OUTPUT_ROOT}/evals/${ckpt_label}__${root_label}.json"
  if [[ -s "${output}" && "${FORCE}" != "1" ]]; then
    echo "skip existing ${output}"
    return
  fi
  local container="${SESSION}_${ckpt_label}_${root_label}"
  container="${container//[^A-Za-z0-9_]/_}"
  docker rm -f "${container}" >/dev/null 2>&1 || true
  cmd=(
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
    python3 scripts/research_sae_q2_eval_checkpoint_groups.py \
      --candidate-root "${candidate_root}" \
      --checkpoint "${checkpoint}" \
      --output "${output}" \
      --candidate-k "${candidate_k}" \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      --device cuda \
      --matmul-precision high \
      --indexed-doc-bank \
      --profile-name "${ckpt_label}:${root_label}"
  )
  if [[ -n "${include_filter}" ]]; then
    cmd+=(--include-substring "${include_filter}")
  fi
  "${cmd[@]}"
}

for root_spec in "${ROOT_SPECS[@]}"; do
  [[ -n "${root_spec}" ]] || continue
  IFS='|' read -r root_label candidate_root include_filter candidate_k <<<"${root_spec}"
  for ckpt_spec in "${CHECKPOINT_SPECS[@]}"; do
    IFS='|' read -r ckpt_label checkpoint <<<"${ckpt_spec}"
    echo "eval ${ckpt_label} on ${root_label}"
    run_eval "${ckpt_label}" "${checkpoint}" "${root_label}" "${candidate_root}" "${include_filter}" "${candidate_k}"
  done
done

python3 "${REPO_ROOT}/scripts/research_sae_qa_broad_validation_report.py" \
  --eval-dir "${OUTPUT_ROOT}/evals" \
  --output-json "${OUTPUT_ROOT}/broad_validation_summary.json" \
  --output-md "${OUTPUT_ROOT}/broad_validation_summary.md" \
  --baseline-label m5b_step9000 \
  --anchor-label m6e_step4000

echo "==== QA M7-0 broad validation done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' \
RUNS_ROOT='${RUNS_ROOT}' OUTPUT_ROOT='${OUTPUT_ROOT}' IMAGE='${IMAGE}' \
SESSION='${SESSION}' EVAL_BATCH_SIZE='${EVAL_BATCH_SIZE}' FORCE='${FORCE}' \
bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started tmux=${SESSION}"
echo "log=${LOG_PATH}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
