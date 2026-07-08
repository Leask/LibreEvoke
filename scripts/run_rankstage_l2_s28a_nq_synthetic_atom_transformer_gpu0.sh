#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s28a-nq-synthetic-atom-transformer_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s28a_nq_synthetic_atom_transformer_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s28-nq-synthetic-transformer-v1/${RUN_NAME}}"
DATA_ROOT="${DATA_ROOT:-${RUNS_ROOT}/rankstage-l2-s28-nq-synthetic-transformer-v1/data/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"
FORCE_SPLIT="${FORCE_SPLIT:-0}"

SOURCE_ROOT="${SOURCE_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s27c-sae-synthetic-nq-train-full_20260707T113435Z/candidate_roots/nq_m6e_sae_top20_qwen_pseudo}"
CQADUPSTACK_TEST_ROOT="${CQADUPSTACK_TEST_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s27c-sae-synthetic-cqadupstack-train-full_20260707T053210Z/candidate_roots/cqadupstack_m6e_sae_top20_qwen_pseudo}"
SPLIT_ROOT="${SPLIT_ROOT:-${DATA_ROOT}/candidate_roots/nq_m6e_sae_top20_qwen_pseudo_split}"
TRAIN_ROOT="${TRAIN_ROOT:-${SPLIT_ROOT}/train}"
EVAL_ROOT="${EVAL_ROOT:-${SPLIT_ROOT}/holdout}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

CANDIDATE_K="${CANDIDATE_K:-20}"
TRAIN_FRACTION="${TRAIN_FRACTION:-0.90}"
TRAIN_STEPS="${TRAIN_STEPS:-3000}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
EVAL_EVERY="${EVAL_EVERY:-100}"
LR="${LR:-3.0e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1.0e-4}"
ATOM_DIM="${ATOM_DIM:-96}"
POOL_TOPK="${POOL_TOPK:-128}"
D_MODEL="${D_MODEL:-256}"
TRANSFORMER_LAYERS="${TRANSFORMER_LAYERS:-4}"
TRANSFORMER_HEADS="${TRANSFORMER_HEADS:-8}"
TRANSFORMER_FFN="${TRANSFORMER_FFN:-768}"
DROPOUT="${DROPOUT:-0.10}"
BASE_BM25_WEIGHT="${BASE_BM25_WEIGHT:-0.0}"
DELTA_ACTIVATION="${DELTA_ACTIVATION:-tanh}"
DELTA_SCALE="${DELTA_SCALE:-1.0}"
LOSS_MULTI_CE="${LOSS_MULTI_CE:-0.45}"
LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.40}"
LOSS_TEACHER_RANK_PAIRWISE="${LOSS_TEACHER_RANK_PAIRWISE:-0.15}"
LOSS_M6E_NOHARM="${LOSS_M6E_NOHARM:-0.02}"
LOSS_BM25_NOHARM="${LOSS_BM25_NOHARM:-0.0}"
LOSS_ORIGINAL_NOHARM="${LOSS_ORIGINAL_NOHARM:-0.0}"
LOSS_DELTA_L1="${LOSS_DELTA_L1:-0.001}"
SEED="${SEED:-42680}"
SAVE_STEPS="${SAVE_STEPS:-500,1000,1500,2000,2500,3000}"

mkdir -p "${LOG_ROOT}" "${RUNS_ROOT}"

if tmux has-session -t "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION_NAME}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" && -s "${OUTPUT_ROOT}/rankstage_l2_atom_transformer_summary.json" ]]; then
  echo "completed output exists: ${OUTPUT_ROOT}/rankstage_l2_atom_transformer_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${SOURCE_ROOT}/candidate_rows.jsonl" \
  "${SOURCE_ROOT}/queries.jsonl" \
  "${SOURCE_ROOT}/documents.jsonl" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/split_rankstage_l2_candidate_root.py" \
  "${REPO_ROOT}/scripts/train_rankstage_l2_atom_transformer_reranker.py" \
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

mkdir -p "${OUTPUT_ROOT}" "${DATA_ROOT}" "${SPLIT_ROOT}"
echo "==== RankStage-L2 S28a NQ synthetic atom transformer start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "source_root=${SOURCE_ROOT}"
echo "split_root=${SPLIT_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "cqadupstack_test_root=${CQADUPSTACK_TEST_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} train_fraction=${TRAIN_FRACTION} steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "arch=atom_dim:${ATOM_DIM} pool_topk:${POOL_TOPK} d_model:${D_MODEL} layers:${TRANSFORMER_LAYERS} heads:${TRANSFORMER_HEADS} ffn:${TRANSFORMER_FFN} dropout:${DROPOUT}"
echo "residual=activation:${DELTA_ACTIVATION} scale:${DELTA_SCALE} base_bm25_weight:${BASE_BM25_WEIGHT}"
echo "losses=multi_ce:${LOSS_MULTI_CE} teacher_kl:${LOSS_TEACHER_KL} teacher_rank:${LOSS_TEACHER_RANK_PAIRWISE} m6e_noharm:${LOSS_M6E_NOHARM} bm25_noharm:${LOSS_BM25_NOHARM} original_noharm:${LOSS_ORIGINAL_NOHARM} delta_l1:${LOSS_DELTA_L1}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

if [[ "${FORCE_SPLIT}" == "1" || ! -s "${TRAIN_ROOT}/candidate_rows.jsonl" || ! -s "${EVAL_ROOT}/candidate_rows.jsonl" ]]; then
  echo "[split] \$(date -Is)"
  PYTHONPATH="${REPO_ROOT}/scripts" python3 "${REPO_ROOT}/scripts/split_rankstage_l2_candidate_root.py" \\
    --input-root "${SOURCE_ROOT}" \\
    --output-root "${SPLIT_ROOT}" \\
    --train-name train \\
    --eval-name holdout \\
    --train-fraction "${TRAIN_FRACTION}" \\
    --seed "${SEED}"
else
  echo "[split] reuse existing split roots"
fi

echo "[root_counts] \$(date -Is)"
TRAIN_ROOT="${TRAIN_ROOT}" EVAL_ROOT="${EVAL_ROOT}" SOURCE_ROOT="${SOURCE_ROOT}" CQADUPSTACK_TEST_ROOT="${CQADUPSTACK_TEST_ROOT}" python3 - <<'PY'
import json
import os
from pathlib import Path

for name in ("SOURCE_ROOT", "TRAIN_ROOT", "EVAL_ROOT", "CQADUPSTACK_TEST_ROOT"):
    root = Path(os.environ[name])
    path = root / "candidate_rows.jsonl"
    if not path.is_file():
        print(json.dumps({"root": name, "path": str(path), "exists": False}, sort_keys=True), flush=True)
        continue
    rows = sum(1 for line in path.open(encoding="utf-8") if line.strip())
    print(json.dumps({"root": name, "path": str(path), "candidate_rows": rows}, sort_keys=True), flush=True)
PY

test_root_args=()
if [[ -s "${CQADUPSTACK_TEST_ROOT}/candidate_rows.jsonl" ]]; then
  test_root_args+=(--test-root "${CQADUPSTACK_TEST_ROOT}")
fi

container="${SESSION_NAME}_train"
container="\${container//[^A-Za-z0-9_]/_}"
docker rm -f "\${container}" >/dev/null 2>&1 || true
echo "[train] \$(date -Is)"
docker run --rm \\
  --name "\${container}" \\
  --gpus "device=0" \\
  --shm-size 8g \\
  --ipc=host \\
  --ulimit memlock=-1 \\
  --ulimit stack=67108864 \\
  -e CUDA_VISIBLE_DEVICES=0 \\
  -e NVIDIA_VISIBLE_DEVICES=0 \\
  -e PYTHONUNBUFFERED=1 \\
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_ROOT}/src" \\
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \\
  -v "${REPO_ROOT}:${REPO_ROOT}" \\
  -w "${REPO_ROOT}" \\
  "${IMAGE}" \\
  python3 scripts/train_rankstage_l2_atom_transformer_reranker.py \\
    --train-root "${TRAIN_ROOT}" \\
    --eval-root "${EVAL_ROOT}" \\
    "\${test_root_args[@]}" \\
    --init-checkpoint "${INIT_CHECKPOINT}" \\
    --output-dir "${OUTPUT_ROOT}" \\
    --run-name "${RUN_NAME}" \\
    --candidate-k "${CANDIDATE_K}" \\
    --steps "${TRAIN_STEPS}" \\
    --batch-size "${TRAIN_BATCH_SIZE}" \\
    --eval-batch-size "${EVAL_BATCH_SIZE}" \\
    --lr "${LR}" \\
    --weight-decay "${WEIGHT_DECAY}" \\
    --atom-dim "${ATOM_DIM}" \\
    --pool-topk "${POOL_TOPK}" \\
    --d-model "${D_MODEL}" \\
    --transformer-layers "${TRANSFORMER_LAYERS}" \\
    --transformer-heads "${TRANSFORMER_HEADS}" \\
    --transformer-ffn "${TRANSFORMER_FFN}" \\
    --dropout "${DROPOUT}" \\
    --base-bm25-weight "${BASE_BM25_WEIGHT}" \\
    --delta-activation "${DELTA_ACTIVATION}" \\
    --delta-scale "${DELTA_SCALE}" \\
    --loss-multi-ce "${LOSS_MULTI_CE}" \\
    --loss-teacher-kl "${LOSS_TEACHER_KL}" \\
    --loss-teacher-rank-pairwise "${LOSS_TEACHER_RANK_PAIRWISE}" \\
    --loss-m6e-noharm "${LOSS_M6E_NOHARM}" \\
    --loss-bm25-noharm "${LOSS_BM25_NOHARM}" \\
    --loss-original-noharm "${LOSS_ORIGINAL_NOHARM}" \\
    --loss-delta-l1 "${LOSS_DELTA_L1}" \\
    --selection-label head_model \\
    --selection-metric ndcg@20 \\
    --eval-every "${EVAL_EVERY}" \\
    --save-checkpoint-steps "${SAVE_STEPS}" \\
    --seed "${SEED}" \\
    --device cuda \\
    --indexed-doc-bank

echo "==== RankStage-L2 S28a NQ synthetic atom transformer done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
echo "data_root=${DATA_ROOT}"
