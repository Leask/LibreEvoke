#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B0 frozen candidate/oldpos profile eval on GPU0.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b0-a1-frozen-profile-candidate-eval-v1}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"

A1_CHECKPOINT="${A1_CHECKPOINT:-${RUNS_ROOT}/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/bm25sae_stagea_best.pt}"
A1_IDF="${A1_IDF:-${RUNS_ROOT}/ii42-q2-stagea-simplea13-lt-a1-anneal-b2000-v1/df_idf_snapshots/step002000_train_ema.pt}"
H160_ROOT="${H160_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean}"
GATE_ROOT="${GATE_ROOT:-${H160_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"
OLDPOS_ROOT="${OLDPOS_ROOT:-${RUNS_ROOT}/ii42-q2-stagea-a2-oldpos-inject-h160-root-allrows-v2}"

CANDIDATE_K="${CANDIDATE_K:-160}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

for path in \
  "${A1_CHECKPOINT}" \
  "${A1_IDF}" \
  "${GATE_ROOT}/candidate_rows.jsonl" \
  "${OLDPOS_ROOT}/candidate_rows.jsonl" \
  "${REPO_ROOT}/scripts/research_sae_q2_eval_checkpoint_groups.py" \
  "${DIFFSAE_ROOT}/src/diffsae/sae.py"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== Q2 Stage-B B0 candidate profile eval start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_dir=${OUTPUT_DIR}"
echo "checkpoint=${A1_CHECKPOINT}"
echo "idf=${A1_IDF}"
echo "gate_root=${GATE_ROOT}"
echo "oldpos_root=${OLDPOS_ROOT}"
echo "log=${LOG_PATH}"

mkdir -p "${OUTPUT_DIR}"

run_eval() {
  local profile="\$1"
  local root_label="\$2"
  local root_path="\$3"
  local latent_weight="\$4"
  local sparse_weight="\$5"
  local semantic_weight="\$6"
  local bm25_weight="\$7"
  local output="${OUTPUT_DIR}/\${root_label}_\${profile}.json"
  local container="${SESSION_NAME}_\${root_label}_\${profile}"
  container="\${container//[^A-Za-z0-9_]/_}"
  echo "== \$(date -Is) profile=\${profile} root=\${root_label} =="
  docker rm -f "\${container}" >/dev/null 2>&1 || true
  docker run --rm \
    --name "\${container}" \
    --gpus device=0 \
    --shm-size 8g \
    --ipc=host \
    -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_VISIBLE_DEVICES=0 \
    -e PYTHONUNBUFFERED=1 \
    -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \
    -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
    -v "${REPO_ROOT}:${REPO_ROOT}" \
    -w "${REPO_ROOT}" \
    "${IMAGE}" \
    python3 scripts/research_sae_q2_eval_checkpoint_groups.py \
      --candidate-root "\${root_path}" \
      --checkpoint "${A1_CHECKPOINT}" \
      --latent-idf-snapshot "${A1_IDF}" \
      --output "\${output}" \
      --candidate-k "${CANDIDATE_K}" \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      --device cuda \
      --matmul-precision high \
      --indexed-doc-bank \
      --profile-name "\${profile}" \
      --override-m310-latent-weight "\${latent_weight}" \
      --override-m310-sparse-dot-weight "\${sparse_weight}" \
      --override-score-fusion-sae-weight "\${semantic_weight}" \
      --override-score-fusion-bm25-weight "\${bm25_weight}" \
      --include-substring oldpos_injected \
      --include-substring q2_a2_oldpos_injection
}

run_all_profiles() {
  local root_label="\$1"
  local root_path="\$2"
  run_eval latent_only "\${root_label}" "\${root_path}" 1.0 0.0 1.0 0.000001
  run_eval latent_bm25_046 "\${root_label}" "\${root_path}" 1.0 0.0 1.0 0.46
  run_eval b_low "\${root_label}" "\${root_path}" 1.0 0.5 1.0 0.46
  run_eval b_m310 "\${root_label}" "\${root_path}" 1.0 1.0 1.0 0.75
}

run_all_profiles gate "${GATE_ROOT}"
run_all_profiles oldpos "${OLDPOS_ROOT}"

python3 - <<'PY'
import json
from pathlib import Path

root = Path("${OUTPUT_DIR}")
rows = []
for path in sorted(root.glob("*.json")):
    payload = json.loads(path.read_text())
    group = payload["groups"]["all"]
    rows.append({
        "file": path.name,
        "profile": payload.get("profile_name"),
        "checkpoint": payload.get("checkpoint"),
        "rows": group["rows"],
        "sae_mrr20": group["sae_model"]["mrr@20"],
        "sae_hit20": group["sae_model"]["hit@20"],
        "bm25_sae_mrr20": group["bm25_sae_model"]["mrr@20"],
        "bm25_sae_hit20": group["bm25_sae_model"]["hit@20"],
    })
summary = {"rows": rows}
(root / "b0_candidate_profile_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True),
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "==== Q2 Stage-B B0 candidate profile eval done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_dir=${OUTPUT_DIR}"
