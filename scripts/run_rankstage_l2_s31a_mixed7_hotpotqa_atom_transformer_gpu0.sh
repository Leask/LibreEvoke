#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s31a-mixed7-hotpotqa-atom-transformer_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s31a_mixed7_hotpotqa_atom_transformer_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/${RUN_NAME}}"
DATA_ROOT="${DATA_ROOT:-${RUNS_ROOT}/rankstage-l2-s31-mixed7-hotpotqa-transformer-v1/data/${RUN_NAME}}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"
FORCE_DATA="${FORCE_DATA:-0}"

NQ_ROOT="${NQ_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s27c-sae-synthetic-nq-train-full_20260707T113435Z/candidate_roots/nq_m6e_sae_top20_qwen_pseudo}"
CQADUPSTACK_ROOT="${CQADUPSTACK_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s27c-sae-synthetic-cqadupstack-train-full_20260707T053210Z/candidate_roots/cqadupstack_m6e_sae_top20_qwen_pseudo}"
SCIDOCS_ROOT="${SCIDOCS_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s29a-sae-synthetic-scidocs-train-full_20260707T190234Z/candidate_roots/scidocs_m6e_sae_top20_qwen_pseudo}"
TREC_COVID_ROOT="${TREC_COVID_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s29b-sae-synthetic-trec-covid-train-full_20260707T190804Z/candidate_roots/trec-covid_m6e_sae_top20_qwen_pseudo}"
FIQA_ROOT="${FIQA_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s29f-sae-synthetic-fiqa-train-full_20260707T195939Z/candidate_roots/fiqa_m6e_sae_top20_qwen_pseudo}"
NFCORPUS_ROOT="${NFCORPUS_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s29g-sae-synthetic-nfcorpus-train-full_20260707T201211Z/candidate_roots/nfcorpus_m6e_sae_top20_qwen_pseudo}"
HOTPOTQA_ROOT="${HOTPOTQA_ROOT:-${RUNS_ROOT}/rankstage-l2-s27-sae-synthetic-large-v1/ii42-rankstage-l2-s30b-sae-synthetic-hotpotqa-train-subset-q20000-bg150000_20260707T213930Z/candidate_roots/hotpotqa_m6e_sae_top20_qwen_pseudo}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

SPLIT_ROOT="${SPLIT_ROOT:-${DATA_ROOT}/splits}"
TRAIN_ROOT="${TRAIN_ROOT:-${DATA_ROOT}/candidate_roots/mixed7_train_balanced}"
EVAL_ROOT="${EVAL_ROOT:-${DATA_ROOT}/candidate_roots/mixed7_holdout_balanced}"
TRAIN_FRACTION="${TRAIN_FRACTION:-0.90}"
MAX_TRAIN_ROWS_PER_ROOT="${MAX_TRAIN_ROWS_PER_ROOT:-3000}"
MAX_EVAL_ROWS_PER_ROOT="${MAX_EVAL_ROWS_PER_ROOT:-500}"

CANDIDATE_K="${CANDIDATE_K:-20}"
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
SELECTION_AGGREGATE="${SELECTION_AGGREGATE:-source_family_macro}"
SELECTION_MIN_GROUP_ROWS="${SELECTION_MIN_GROUP_ROWS:-20}"
SEED="${SEED:-43110}"
SAVE_STEPS="${SAVE_STEPS:-500,1000,1500,2000,2500,3000}"

ROOT_LABELS=(nq cqadupstack scidocs trec-covid fiqa nfcorpus hotpotqa)
ROOT_PATHS=(
  "${NQ_ROOT}"
  "${CQADUPSTACK_ROOT}"
  "${SCIDOCS_ROOT}"
  "${TREC_COVID_ROOT}"
  "${FIQA_ROOT}"
  "${NFCORPUS_ROOT}"
  "${HOTPOTQA_ROOT}"
)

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

for root in "${ROOT_PATHS[@]}"; do
  if [[ ! -s "${root}/candidate_rows.jsonl" ]]; then
    echo "missing input: ${root}/candidate_rows.jsonl" >&2
    exit 1
  fi
done

for path in \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/split_rankstage_l2_candidate_root.py" \
  "${REPO_ROOT}/scripts/build_rankstage_l2_balanced_mixed_root.py" \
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

mkdir -p "${OUTPUT_ROOT}" "${DATA_ROOT}" "${SPLIT_ROOT}" "${TRAIN_ROOT}" "${EVAL_ROOT}"
echo "==== RankStage-L2 S31a mixed7 HotpotQA atom transformer start \$(date -Is) ===="
echo "run_name=${RUN_NAME}"
echo "output_root=${OUTPUT_ROOT}"
echo "data_root=${DATA_ROOT}"
echo "roots=nq:${NQ_ROOT} cqadupstack:${CQADUPSTACK_ROOT} scidocs:${SCIDOCS_ROOT} trec-covid:${TREC_COVID_ROOT} fiqa:${FIQA_ROOT} nfcorpus:${NFCORPUS_ROOT} hotpotqa:${HOTPOTQA_ROOT}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "split=train_fraction:${TRAIN_FRACTION} max_train_rows_per_root:${MAX_TRAIN_ROWS_PER_ROOT} max_eval_rows_per_root:${MAX_EVAL_ROWS_PER_ROOT}"
echo "selection=${SELECTION_AGGREGATE}.head_model.ndcg@20 min_group_rows=${SELECTION_MIN_GROUP_ROWS}"
echo "candidate_k=${CANDIDATE_K} steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "arch=atom_dim:${ATOM_DIM} pool_topk:${POOL_TOPK} d_model:${D_MODEL} layers:${TRANSFORMER_LAYERS} heads:${TRANSFORMER_HEADS} ffn:${TRANSFORMER_FFN} dropout:${DROPOUT}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=${LOG_PATH}"

ROOT_LABELS=(nq cqadupstack scidocs trec-covid fiqa nfcorpus hotpotqa)
ROOT_PATHS=(
  "${NQ_ROOT}"
  "${CQADUPSTACK_ROOT}"
  "${SCIDOCS_ROOT}"
  "${TREC_COVID_ROOT}"
  "${FIQA_ROOT}"
  "${NFCORPUS_ROOT}"
  "${HOTPOTQA_ROOT}"
)

for index in "\${!ROOT_LABELS[@]}"; do
  label="\${ROOT_LABELS[\${index}]}"
  input_root="\${ROOT_PATHS[\${index}]}"
  output_root="${SPLIT_ROOT}/\${label}"
  if [[ "${FORCE_DATA}" == "1" || ! -s "\${output_root}/train/candidate_rows.jsonl" || ! -s "\${output_root}/holdout/candidate_rows.jsonl" ]]; then
    echo "[split:\${label}] \$(date -Is)"
    PYTHONPATH="${REPO_ROOT}/scripts" python3 "${REPO_ROOT}/scripts/split_rankstage_l2_candidate_root.py" \\
      --input-root "\${input_root}" \\
      --output-root "\${output_root}" \\
      --train-name train \\
      --eval-name holdout \\
      --train-fraction "${TRAIN_FRACTION}" \\
      --seed "${SEED}"
  else
    echo "[split:\${label}] reuse existing split"
  fi
done

train_inputs=()
eval_inputs=()
for label in "\${ROOT_LABELS[@]}"; do
  train_inputs+=(--input-root "${SPLIT_ROOT}/\${label}/train")
  eval_inputs+=(--input-root "${SPLIT_ROOT}/\${label}/holdout")
done

if [[ "${FORCE_DATA}" == "1" || ! -s "${TRAIN_ROOT}/candidate_rows.jsonl" ]]; then
  echo "[balanced_train] \$(date -Is)"
  PYTHONPATH="${REPO_ROOT}/scripts" python3 "${REPO_ROOT}/scripts/build_rankstage_l2_balanced_mixed_root.py" \\
    "\${train_inputs[@]}" \\
    --output-root "${TRAIN_ROOT}" \\
    --source-prefix rankstage_l2_s31a_mixed7_train \\
    --split train \\
    --max-rows-per-root "${MAX_TRAIN_ROWS_PER_ROOT}" \\
    --seed "${SEED}"
else
  echo "[balanced_train] reuse existing root"
fi

if [[ "${FORCE_DATA}" == "1" || ! -s "${EVAL_ROOT}/candidate_rows.jsonl" ]]; then
  echo "[balanced_eval] \$(date -Is)"
  PYTHONPATH="${REPO_ROOT}/scripts" python3 "${REPO_ROOT}/scripts/build_rankstage_l2_balanced_mixed_root.py" \\
    "\${eval_inputs[@]}" \\
    --output-root "${EVAL_ROOT}" \\
    --source-prefix rankstage_l2_s31a_mixed7_holdout \\
    --split holdout \\
    --max-rows-per-root "${MAX_EVAL_ROWS_PER_ROOT}" \\
    --seed "$((SEED + 1))"
else
  echo "[balanced_eval] reuse existing root"
fi

echo "[root_counts] \$(date -Is)"
TRAIN_ROOT="${TRAIN_ROOT}" EVAL_ROOT="${EVAL_ROOT}" python3 - <<'PY'
import json
import os
from pathlib import Path

for name in ("TRAIN_ROOT", "EVAL_ROOT"):
    root = Path(os.environ[name])
    rows = sum(1 for line in (root / "candidate_rows.jsonl").open(encoding="utf-8") if line.strip())
    summary = json.loads((root / "balanced_mixed_summary.json").read_text(encoding="utf-8"))
    print(json.dumps({"root": name, "path": str(root), "candidate_rows": rows, "sources": summary["sources"]}, sort_keys=True), flush=True)
PY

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
    --selection-aggregate "${SELECTION_AGGREGATE}" \\
    --selection-min-group-rows "${SELECTION_MIN_GROUP_ROWS}" \\
    --eval-every "${EVAL_EVERY}" \\
    --save-checkpoint-steps "${SAVE_STEPS}" \\
    --seed "${SEED}" \\
    --device cuda \\
    --indexed-doc-bank

echo "==== RankStage-L2 S31a mixed7 HotpotQA atom transformer done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
echo "data_root=${DATA_ROOT}"
