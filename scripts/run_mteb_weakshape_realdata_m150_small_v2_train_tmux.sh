#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
PYTHON="${PYTHON:-/home/huoju/venvs/te-cu13/bin/python}"

RUN_NAME="${RUN_NAME:-ii42-mteb-weakshape-realdata-m150-small-v2}"
SESSION_NAME="${SESSION_NAME:-${RUN_NAME//-/_}}"
DATA_ROOT="${DATA_ROOT:-${RUNS_ROOT}/ii42-mteb-weakshape-realdata-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT}/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
INIT_LABEL="${INIT_LABEL:-m150_a1_c6_dense_miss}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/bm25sae-m150-a1-c6-official-dense-miss-v1/bm25sae_stageb_best.pt}"

STEPS="${STEPS:-500}"
ST_AFTER="${ST_AFTER:-350}"
BATCH_SIZE="${BATCH_SIZE:-16}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
EVAL_EVERY="${EVAL_EVERY:-50}"
LR="${LR:-5.0e-6}"
FORCE_SESSION="${FORCE_SESSION:-0}"

mkdir -p "${LOG_ROOT}" "${OUTPUT_DIR}"

for required_path in \
  "${PYTHON}" \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \
  "${DIFFSAE_ROOT}/src/diffsae" \
  "${INIT_CHECKPOINT}" \
  "${DATA_ROOT}/train/candidate_rows.jsonl" \
  "${DATA_ROOT}/train/documents.jsonl" \
  "${DATA_ROOT}/train/queries.jsonl" \
  "${DATA_ROOT}/dev/candidate_rows.jsonl" \
  "${DATA_ROOT}/dev/documents.jsonl" \
  "${DATA_ROOT}/dev/queries.jsonl"
do
  if [[ ! -s "${required_path}" ]]; then
    echo "missing required path: ${required_path}" >&2
    exit 1
  fi
done

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  if [[ "${FORCE_SESSION}" != "1" ]]; then
    exit 1
  fi
fi

cat >"${HOST_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -Eeuo pipefail

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src:\${PYTHONPATH:-}"

REPO_ROOT="${REPO_ROOT}"
PYTHON="${PYTHON}"
DATA_ROOT="${DATA_ROOT}"
OUTPUT_DIR="${OUTPUT_DIR}"
INIT_CHECKPOINT="${INIT_CHECKPOINT}"
INIT_LABEL="${INIT_LABEL}"
RUN_NAME="${RUN_NAME}"
STEPS="${STEPS}"
ST_AFTER="${ST_AFTER}"
BATCH_SIZE="${BATCH_SIZE}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE}"
EVAL_EVERY="${EVAL_EVERY}"
LR="${LR}"

cd "\${REPO_ROOT}"

echo "==== weakshape realdata \${INIT_LABEL} small v2 train start \$(date -Is) ===="
echo "run_name=\${RUN_NAME}"
echo "data_root=\${DATA_ROOT}"
echo "output_dir=\${OUTPUT_DIR}"
echo "init_label=\${INIT_LABEL}"
echo "init_checkpoint=\${INIT_CHECKPOINT}"
echo "steps=\${STEPS} st_after=\${ST_AFTER} batch_size=\${BATCH_SIZE} eval_batch_size=\${EVAL_BATCH_SIZE} eval_every=\${EVAL_EVERY} lr=\${LR}"
echo "recipe=lower_lr_shorter_no_reconstruction_lower_rank_losses"
echo "host=\$(hostname) user=\$(whoami) pid=\$\$"

"\${PYTHON}" scripts/research_sae_m130_bm25sae_stage_b_train.py \
  --train-root "\${DATA_ROOT}/train" \
  --eval-root "\${DATA_ROOT}/dev" \
  --output-dir "\${OUTPUT_DIR}" \
  --init-checkpoint "\${INIT_CHECKPOINT}" \
  --run-name "\${RUN_NAME}" \
  --checkpoint-id "\${RUN_NAME}" \
  --lineage "\${INIT_LABEL} + BEIR weakshape realdata train/dev conservative-v2" \
  --experiment-stage "MTEB-weakshape-realdata-small-v2" \
  --stage-b-rows-label "beir-weakshape-realdata-v1" \
  --steps "\${STEPS}" \
  --st-after "\${ST_AFTER}" \
  --batch-size "\${BATCH_SIZE}" \
  --eval-batch-size "\${EVAL_BATCH_SIZE}" \
  --eval-every "\${EVAL_EVERY}" \
  --lr "\${LR}" \
  --candidate-k 80 \
  --n-features 16384 \
  --feature-k 96 \
  --retrieval-k 10 \
  --loss-recall 0.5 \
  --loss-single-ce 0.1 \
  --loss-multi-ce 0.6 \
  --loss-complement 0.20 \
  --loss-teacher-kl 0.05 \
  --loss-row-pairwise-preference 0.05 \
  --loss-final-hard-pairwise 0.02 \
  --loss-sae-hard-pairwise 0.02 \
  --loss-final-graded-pairwise 0.02 \
  --loss-sae-graded-pairwise 0.02 \
  --loss-reconstruction 0.0 \
  --loss-k-budget 0.0 \
  --graded-pairwise-positive-min-grade 1.0 \
  --graded-pairwise-negative-max-grade 0.0 \
  --indexed-doc-bank \
  --amp-dtype bf16 \
  --matmul-precision high \
  --optimizer-fused auto \
  --selection-hit-k 10

echo "==== weakshape realdata \${INIT_LABEL} small v2 train done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"

echo "starting tmux session ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' > '${LOG_PATH}' 2>&1"
