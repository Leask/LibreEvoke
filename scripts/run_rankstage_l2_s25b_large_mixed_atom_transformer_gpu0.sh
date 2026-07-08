#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
M150_BEIR_ROOT="${M150_BEIR_ROOT:-${RUNS_ROOT}/m150-beir-full-pplx}"
M310B_OFFICIAL_ROOT="${M310B_OFFICIAL_ROOT:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s25b-large-mixed-atom-transformer_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s25b_large_mixed_atom_transformer_${RUN_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/rankstage-l2-s25-large-mixed-atom-transformer-v1/${RUN_NAME}}"
DATA_ROOT="${DATA_ROOT:-${RUNS_ROOT}/rankstage-l2-s25-large-mixed-data-v1/${RUN_NAME}}"
AUDIT_ROOT="${AUDIT_ROOT:-${OUTPUT_ROOT}/data_audit}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION_NAME}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION_NAME}.host.sh}"
FORCE="${FORCE:-0}"

P0_MANIFEST="${P0_MANIFEST:-${RUNS_ROOT}/rankstage-l-p0-eval-freeze-v1/rankstage_l_eval_manifest.json}"
Q1_OOD_VALIDATION_MANIFEST="${Q1_OOD_VALIDATION_MANIFEST:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_validation_full_20260705T130411Z/manifest/rankstage_l_q1_ood_manifest.json}"
Q1_OOD_TEST_MANIFEST="${Q1_OOD_TEST_MANIFEST:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_test_full_20260705T130411Z/manifest/rankstage_l_q1_ood_manifest.json}"
Q1_OOD_UNIQUE_MANIFEST="${Q1_OOD_UNIQUE_MANIFEST:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_unique_q1024_20260705T114542Z/manifest/rankstage_l_q1_ood_manifest.json}"

P15_TRAIN_SCORE="${P15_TRAIN_SCORE:-${RUNS_ROOT}/rankstage-l-p15b-train-audit-v1/qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z/calibrated/depth20/qwen4_train_depth100_local20_p15b_manifest_20260706T031857Z_train_top100_depth20_negative_log_rank_a0p5.scores.jsonl}"
P12_VALIDATION_SCORE="${P12_VALIDATION_SCORE:-${RUNS_ROOT}/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z/calibrated/depth20/qwen4_base_p12_depth_sweep_val_full_20260705T151446Z_validation_top100_depth20_negative_log_rank_a0p5.scores.jsonl}"
P12_TEST_SCORE="${P12_TEST_SCORE:-${RUNS_ROOT}/rankstage-l-p12-depth-sweep-v1/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z/calibrated/depth20/qwen4_base_p12_depth_sweep_test_full_20260705T180121Z_test_top100_depth20_negative_log_rank_a0p5.scores.jsonl}"
Q1_OOD_VALIDATION_SCORE="${Q1_OOD_VALIDATION_SCORE:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_validation_full_20260705T130411Z/calibrated/qwen4_base_a0p5_q1_gate_dev_ood_validation_full_20260705T130411Z_validation_top20_local20_negative_log_rank_a0p5.scores.jsonl}"
Q1_OOD_TEST_SCORE="${Q1_OOD_TEST_SCORE:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_test_full_20260705T130411Z/calibrated/qwen4_base_a0p5_q1_gate_dev_ood_test_full_20260705T130411Z_test_top20_local20_negative_log_rank_a0p5.scores.jsonl}"
Q1_OOD_UNIQUE_SCORE="${Q1_OOD_UNIQUE_SCORE:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_unique_q1024_20260705T114542Z/calibrated/qwen4_base_a0p5_q1_gate_dev_ood_unique_q1024_20260705T114542Z_all_top20_local20_negative_log_rank_a0p5.scores.jsonl}"

INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m6e-capacity-q192d384-fromzero-b10000-v1/bm25sae_stagea_step4000.pt}"

CANDIDATE_K="${CANDIDATE_K:-20}"
TRAIN_STEPS="${TRAIN_STEPS:-2000}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
EVAL_EVERY="${EVAL_EVERY:-100}"
LR="${LR:-5.0e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1.0e-4}"
ATOM_DIM="${ATOM_DIM:-64}"
POOL_TOPK="${POOL_TOPK:-96}"
D_MODEL="${D_MODEL:-128}"
TRANSFORMER_LAYERS="${TRANSFORMER_LAYERS:-2}"
TRANSFORMER_HEADS="${TRANSFORMER_HEADS:-4}"
TRANSFORMER_FFN="${TRANSFORMER_FFN:-256}"
DROPOUT="${DROPOUT:-0.10}"
BASE_BM25_WEIGHT="${BASE_BM25_WEIGHT:-0.45}"
DELTA_ACTIVATION="${DELTA_ACTIVATION:-linear}"
DELTA_SCALE="${DELTA_SCALE:-1.0}"
LOSS_MULTI_CE="${LOSS_MULTI_CE:-0.40}"
LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.40}"
LOSS_TEACHER_RANK_PAIRWISE="${LOSS_TEACHER_RANK_PAIRWISE:-0.20}"
LOSS_M6E_NOHARM="${LOSS_M6E_NOHARM:-0.01}"
LOSS_BM25_NOHARM="${LOSS_BM25_NOHARM:-0.01}"
LOSS_ORIGINAL_NOHARM="${LOSS_ORIGINAL_NOHARM:-0.0}"
LOSS_DELTA_L1="${LOSS_DELTA_L1:-0.002}"
OOD_REPEAT="${OOD_REPEAT:-5}"
OOD_TRAIN_FRACTION="${OOD_TRAIN_FRACTION:-0.80}"
SEED="${SEED:-42560}"
SAVE_STEPS="${SAVE_STEPS:-500,1000,1500,2000}"
MISSING_SCORE_ACTION="${MISSING_SCORE_ACTION:-skip}"
EXPERIMENT_MODE="${EXPERIMENT_MODE:-ood_adapt}"

P15_TRAIN_ROOT="${P15_TRAIN_ROOT:-${DATA_ROOT}/candidate_roots/p15_train_all_local20}"
P12_VALIDATION_ROOT="${P12_VALIDATION_ROOT:-${DATA_ROOT}/candidate_roots/p12_validation_all_local20}"
P12_TEST_ROOT="${P12_TEST_ROOT:-${DATA_ROOT}/candidate_roots/p12_test_all_local20}"
OOD_VALIDATION_ROOT="${OOD_VALIDATION_ROOT:-${DATA_ROOT}/candidate_roots/q1_ood_validation_all_local20}"
OOD_VALIDATION_SPLIT_ROOT="${OOD_VALIDATION_SPLIT_ROOT:-${DATA_ROOT}/candidate_roots/q1_ood_validation_split}"
OOD_TRAIN_ROOT="${OOD_TRAIN_ROOT:-${OOD_VALIDATION_SPLIT_ROOT}/train}"
OOD_HOLDOUT_ROOT="${OOD_HOLDOUT_ROOT:-${OOD_VALIDATION_SPLIT_ROOT}/holdout}"
OOD_TEST_ROOT="${OOD_TEST_ROOT:-${DATA_ROOT}/candidate_roots/q1_ood_test_all_local20}"
OOD_UNIQUE_ROOT="${OOD_UNIQUE_ROOT:-${DATA_ROOT}/candidate_roots/q1_ood_unique_q1024_all_local20}"
MIX_TRAIN_ROOT="${MIX_TRAIN_ROOT:-${DATA_ROOT}/candidate_roots/mixed_p15_ood_train_local20}"

EMBEDDING_ROOTS=(
  "${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_train_pplx_candidate_root_h160_clean"
  "${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_gate_dev_pplx_candidate_root_h160_clean"
  "${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean_regen_20260624/q1_heldout_pplx_candidate_root_h160_clean"
  "${RUNS_ROOT}/m130-pplx-corpus"
)
EMBEDDING_ROOT_MAPS=(
  "climate-fever=${M150_BEIR_ROOT}/climate-fever"
  "cqadupstack=${M150_BEIR_ROOT}/cqadupstack"
  "fiqa=${M310B_OFFICIAL_ROOT}/fiqa"
  "nfcorpus=${M310B_OFFICIAL_ROOT}/nfcorpus"
  "nq=${M150_BEIR_ROOT}/nq"
  "scidocs=${M150_BEIR_ROOT}/scidocs"
  "trec-covid=${M150_BEIR_ROOT}/trec-covid"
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

for path in \
  "${P0_MANIFEST}" \
  "${Q1_OOD_VALIDATION_MANIFEST}" \
  "${Q1_OOD_TEST_MANIFEST}" \
  "${Q1_OOD_UNIQUE_MANIFEST}" \
  "${P15_TRAIN_SCORE}" \
  "${P12_VALIDATION_SCORE}" \
  "${P12_TEST_SCORE}" \
  "${Q1_OOD_VALIDATION_SCORE}" \
  "${Q1_OOD_TEST_SCORE}" \
  "${Q1_OOD_UNIQUE_SCORE}" \
  "${INIT_CHECKPOINT}" \
  "${REPO_ROOT}/scripts/build_rankstage_l_atom_candidate_root.py" \
  "${REPO_ROOT}/scripts/split_rankstage_l2_candidate_root.py" \
  "${REPO_ROOT}/scripts/research_sae_merge_candidate_rows.py" \
  "${REPO_ROOT}/scripts/audit_rankstage_l2_atom_transformer_data.py" \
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

REMOTE_ROOT=${REMOTE_ROOT@Q}
REPO_ROOT=${REPO_ROOT@Q}
DIFFSAE_ROOT=${DIFFSAE_ROOT@Q}
RUNS_ROOT=${RUNS_ROOT@Q}
IMAGE=${IMAGE@Q}
M150_BEIR_ROOT=${M150_BEIR_ROOT@Q}
M310B_OFFICIAL_ROOT=${M310B_OFFICIAL_ROOT@Q}
RUN_NAME=${RUN_NAME@Q}
OUTPUT_ROOT=${OUTPUT_ROOT@Q}
DATA_ROOT=${DATA_ROOT@Q}
AUDIT_ROOT=${AUDIT_ROOT@Q}
LOG_PATH=${LOG_PATH@Q}
P0_MANIFEST=${P0_MANIFEST@Q}
Q1_OOD_VALIDATION_MANIFEST=${Q1_OOD_VALIDATION_MANIFEST@Q}
Q1_OOD_TEST_MANIFEST=${Q1_OOD_TEST_MANIFEST@Q}
Q1_OOD_UNIQUE_MANIFEST=${Q1_OOD_UNIQUE_MANIFEST@Q}
P15_TRAIN_SCORE=${P15_TRAIN_SCORE@Q}
P12_VALIDATION_SCORE=${P12_VALIDATION_SCORE@Q}
P12_TEST_SCORE=${P12_TEST_SCORE@Q}
Q1_OOD_VALIDATION_SCORE=${Q1_OOD_VALIDATION_SCORE@Q}
Q1_OOD_TEST_SCORE=${Q1_OOD_TEST_SCORE@Q}
Q1_OOD_UNIQUE_SCORE=${Q1_OOD_UNIQUE_SCORE@Q}
INIT_CHECKPOINT=${INIT_CHECKPOINT@Q}
CANDIDATE_K=${CANDIDATE_K@Q}
TRAIN_STEPS=${TRAIN_STEPS@Q}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE@Q}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE@Q}
EVAL_EVERY=${EVAL_EVERY@Q}
LR=${LR@Q}
WEIGHT_DECAY=${WEIGHT_DECAY@Q}
ATOM_DIM=${ATOM_DIM@Q}
POOL_TOPK=${POOL_TOPK@Q}
D_MODEL=${D_MODEL@Q}
TRANSFORMER_LAYERS=${TRANSFORMER_LAYERS@Q}
TRANSFORMER_HEADS=${TRANSFORMER_HEADS@Q}
TRANSFORMER_FFN=${TRANSFORMER_FFN@Q}
DROPOUT=${DROPOUT@Q}
BASE_BM25_WEIGHT=${BASE_BM25_WEIGHT@Q}
DELTA_ACTIVATION=${DELTA_ACTIVATION@Q}
DELTA_SCALE=${DELTA_SCALE@Q}
LOSS_MULTI_CE=${LOSS_MULTI_CE@Q}
LOSS_TEACHER_KL=${LOSS_TEACHER_KL@Q}
LOSS_TEACHER_RANK_PAIRWISE=${LOSS_TEACHER_RANK_PAIRWISE@Q}
LOSS_M6E_NOHARM=${LOSS_M6E_NOHARM@Q}
LOSS_BM25_NOHARM=${LOSS_BM25_NOHARM@Q}
LOSS_ORIGINAL_NOHARM=${LOSS_ORIGINAL_NOHARM@Q}
LOSS_DELTA_L1=${LOSS_DELTA_L1@Q}
OOD_REPEAT=${OOD_REPEAT@Q}
OOD_TRAIN_FRACTION=${OOD_TRAIN_FRACTION@Q}
SEED=${SEED@Q}
SAVE_STEPS=${SAVE_STEPS@Q}
MISSING_SCORE_ACTION=${MISSING_SCORE_ACTION@Q}
EXPERIMENT_MODE=${EXPERIMENT_MODE@Q}
P15_TRAIN_ROOT=${P15_TRAIN_ROOT@Q}
P12_VALIDATION_ROOT=${P12_VALIDATION_ROOT@Q}
P12_TEST_ROOT=${P12_TEST_ROOT@Q}
OOD_VALIDATION_ROOT=${OOD_VALIDATION_ROOT@Q}
OOD_VALIDATION_SPLIT_ROOT=${OOD_VALIDATION_SPLIT_ROOT@Q}
OOD_TRAIN_ROOT=${OOD_TRAIN_ROOT@Q}
OOD_HOLDOUT_ROOT=${OOD_HOLDOUT_ROOT@Q}
OOD_TEST_ROOT=${OOD_TEST_ROOT@Q}
OOD_UNIQUE_ROOT=${OOD_UNIQUE_ROOT@Q}
MIX_TRAIN_ROOT=${MIX_TRAIN_ROOT@Q}
SESSION_NAME=${SESSION_NAME@Q}

EMBEDDING_ROOTS=(
$(printf '  %q\n' "${EMBEDDING_ROOTS[@]}")
)
EMBEDDING_ROOT_MAPS=(
$(printf '  %q\n' "${EMBEDDING_ROOT_MAPS[@]}")
)

export AUDIT_ROOT EXPERIMENT_MODE P15_TRAIN_ROOT P12_VALIDATION_ROOT P12_TEST_ROOT
export OOD_VALIDATION_ROOT
export OOD_TRAIN_ROOT OOD_HOLDOUT_ROOT OOD_TEST_ROOT OOD_UNIQUE_ROOT MIX_TRAIN_ROOT

echo "==== RankStage-L2 atom transformer start \$(date -Is) ===="
echo "run_name=\${RUN_NAME}"
echo "output_root=\${OUTPUT_ROOT}"
echo "data_root=\${DATA_ROOT}"
echo "init_checkpoint=\${INIT_CHECKPOINT}"
echo "candidate_k=\${CANDIDATE_K} steps=\${TRAIN_STEPS} batch=\${TRAIN_BATCH_SIZE} lr=\${LR}"
echo "arch=atom_dim:\${ATOM_DIM} pool_topk:\${POOL_TOPK} d_model:\${D_MODEL} layers:\${TRANSFORMER_LAYERS} heads:\${TRANSFORMER_HEADS} ffn:\${TRANSFORMER_FFN} dropout:\${DROPOUT}"
echo "residual=activation:\${DELTA_ACTIVATION} scale:\${DELTA_SCALE} base_bm25_weight:\${BASE_BM25_WEIGHT}"
echo "losses=multi_ce:\${LOSS_MULTI_CE} teacher_kl:\${LOSS_TEACHER_KL} teacher_rank:\${LOSS_TEACHER_RANK_PAIRWISE} m6e_noharm:\${LOSS_M6E_NOHARM} bm25_noharm:\${LOSS_BM25_NOHARM} original_noharm:\${LOSS_ORIGINAL_NOHARM} delta_l1:\${LOSS_DELTA_L1}"
echo "experiment_mode=\${EXPERIMENT_MODE}"
echo "ood_repeat=\${OOD_REPEAT} ood_train_fraction=\${OOD_TRAIN_FRACTION}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"
echo "log_path=\${LOG_PATH}"

mkdir -p "\${OUTPUT_ROOT}" "\${DATA_ROOT}" "\${AUDIT_ROOT}"

build_root() {
  local manifest="\$1"
  local score_file="\$2"
  local output_root="\$3"
  local split="\$4"
  local source_family="\$5"
  local row_weight="\$6"
  echo "[build_root] split=\${split} root=\${output_root} score=\${score_file}"
  local embed_args=()
  for root in "\${EMBEDDING_ROOTS[@]}"; do
    embed_args+=(--embedding-root "\${root}")
  done
  for mapping in "\${EMBEDDING_ROOT_MAPS[@]}"; do
    embed_args+=(--embedding-root-map "\${mapping}")
  done
  PYTHONPATH="\${REPO_ROOT}/scripts" python3 "\${REPO_ROOT}/scripts/build_rankstage_l_atom_candidate_root.py" \
    --manifest "\${manifest}" \
    --score-file "\${score_file}" \
    "\${embed_args[@]}" \
    --output-root "\${output_root}" \
    --split "\${split}" \
    --candidate-k "\${CANDIDATE_K}" \
    --source-family "\${source_family}" \
    --row-weight-mode constant \
    --row-weight "\${row_weight}" \
    --missing-score-action "\${MISSING_SCORE_ACTION}" \
    --missing-embedding-action skip
}

build_root "\${P0_MANIFEST}" "\${P15_TRAIN_SCORE}" "\${P15_TRAIN_ROOT}" train rankstage_l2_s25b_p15_train_all 1.0
build_root "\${P0_MANIFEST}" "\${P12_VALIDATION_SCORE}" "\${P12_VALIDATION_ROOT}" validation rankstage_l2_s25b_p12_validation_all 1.0
build_root "\${P0_MANIFEST}" "\${P12_TEST_SCORE}" "\${P12_TEST_ROOT}" test rankstage_l2_s25b_p12_test_all 1.0
build_root "\${Q1_OOD_VALIDATION_MANIFEST}" "\${Q1_OOD_VALIDATION_SCORE}" "\${OOD_VALIDATION_ROOT}" all rankstage_l2_s25b_q1_ood_validation_all 1.5
build_root "\${Q1_OOD_TEST_MANIFEST}" "\${Q1_OOD_TEST_SCORE}" "\${OOD_TEST_ROOT}" all rankstage_l2_s25b_q1_ood_test_all 1.0
build_root "\${Q1_OOD_UNIQUE_MANIFEST}" "\${Q1_OOD_UNIQUE_SCORE}" "\${OOD_UNIQUE_ROOT}" all rankstage_l2_s25b_q1_ood_unique_q1024_all 1.0

TRAIN_ROOT_FOR_RUN="\${P15_TRAIN_ROOT}"
EVAL_ROOT_FOR_RUN="\${P12_VALIDATION_ROOT}"
test_root_args=(--test-root "\${P12_TEST_ROOT}" --test-root "\${OOD_VALIDATION_ROOT}" --test-root "\${OOD_TEST_ROOT}" --test-root "\${OOD_UNIQUE_ROOT}")
audit_root_args=(
  --candidate-root "\${P15_TRAIN_ROOT}" --candidate-label p15_train_all
  --candidate-root "\${P12_VALIDATION_ROOT}" --candidate-label p12_validation_all
  --candidate-root "\${OOD_VALIDATION_ROOT}" --candidate-label ood_validation_all
  --candidate-root "\${OOD_TEST_ROOT}" --candidate-label ood_test_all
)

if [[ "\${EXPERIMENT_MODE}" == "ood_adapt" ]]; then
  echo "[split_ood_validation] \$(date -Is)"
  PYTHONPATH="\${REPO_ROOT}/scripts" python3 "\${REPO_ROOT}/scripts/split_rankstage_l2_candidate_root.py" \
    --input-root "\${OOD_VALIDATION_ROOT}" \
    --output-root "\${OOD_VALIDATION_SPLIT_ROOT}" \
    --train-name train \
    --eval-name holdout \
    --train-fraction "\${OOD_TRAIN_FRACTION}" \
    --seed "\${SEED}"

  echo "[merge_train] \$(date -Is)"
  merge_args=(--input-root "\${P15_TRAIN_ROOT}")
  for _ in \$(seq 1 "\${OOD_REPEAT}"); do
    merge_args+=(--input-root "\${OOD_TRAIN_ROOT}")
  done
  PYTHONPATH="\${REPO_ROOT}/scripts" python3 "\${REPO_ROOT}/scripts/research_sae_merge_candidate_rows.py" \
    "\${merge_args[@]}" \
    --output-root "\${MIX_TRAIN_ROOT}" \
    --corpus-root "\${RUNS_ROOT}/m130-pplx-corpus" \
    --source-prefix rankstage_l2_s25b_large_mixed \
    --split train \
    --write-filtered-corpus
  TRAIN_ROOT_FOR_RUN="\${MIX_TRAIN_ROOT}"
  EVAL_ROOT_FOR_RUN="\${OOD_HOLDOUT_ROOT}"
  test_root_args=(--test-root "\${P12_VALIDATION_ROOT}" --test-root "\${P12_TEST_ROOT}" --test-root "\${OOD_TEST_ROOT}" --test-root "\${OOD_UNIQUE_ROOT}")
  audit_root_args=(
    --candidate-root "\${P15_TRAIN_ROOT}" --candidate-label p15_train_all
    --candidate-root "\${OOD_HOLDOUT_ROOT}" --candidate-label ood_holdout
    --candidate-root "\${P12_VALIDATION_ROOT}" --candidate-label p12_validation_all
    --candidate-root "\${OOD_TEST_ROOT}" --candidate-label ood_test_all
  )
elif [[ "\${EXPERIMENT_MODE}" == "clean_id" ]]; then
  echo "[mode] clean_id: train=P15 only, selection=P12 validation, OOD roots are final tests only"
else
  echo "unsupported EXPERIMENT_MODE=\${EXPERIMENT_MODE}" >&2
  exit 2
fi

export TRAIN_ROOT_FOR_RUN EVAL_ROOT_FOR_RUN
echo "train_root_for_run=\${TRAIN_ROOT_FOR_RUN}"
echo "eval_root_for_run=\${EVAL_ROOT_FOR_RUN}"
printf 'test_root_args='
printf '%q ' "\${test_root_args[@]}"
printf '\\n'

echo "[root_counts] \$(date -Is)"
python3 - <<'PY'
import json
import os
from pathlib import Path
roots = {
    'p15_train': os.environ['P15_TRAIN_ROOT'],
    'p12_validation': os.environ['P12_VALIDATION_ROOT'],
    'p12_test': os.environ['P12_TEST_ROOT'],
    'ood_validation': os.environ['OOD_VALIDATION_ROOT'],
    'ood_test': os.environ['OOD_TEST_ROOT'],
    'ood_unique': os.environ['OOD_UNIQUE_ROOT'],
    'train_root_for_run': os.environ['TRAIN_ROOT_FOR_RUN'],
    'eval_root_for_run': os.environ['EVAL_ROOT_FOR_RUN'],
    'ood_train': os.environ['OOD_TRAIN_ROOT'],
    'mixed_train': os.environ['MIX_TRAIN_ROOT'],
    'ood_holdout': os.environ['OOD_HOLDOUT_ROOT'],
}
for name, root in roots.items():
    path = Path(root) / 'candidate_rows.jsonl'
    if not path.is_file():
        continue
    rows = sum(1 for line in path.open() if line.strip())
    print(json.dumps({'root': name, 'path': str(path), 'candidate_rows': rows}, sort_keys=True), flush=True)
PY

audit_container="\${SESSION_NAME}_audit"
audit_container="\${audit_container//[^A-Za-z0-9_]/_}"
docker rm -f "\${audit_container}" >/dev/null 2>&1 || true
echo "[audit] \$(date -Is)"
docker run --rm \
  --name "\${audit_container}" \
  --gpus "device=0" \
  --shm-size 8g \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH="\${REPO_ROOT}/scripts:\${DIFFSAE_ROOT}/src" \
  -v "\${REMOTE_ROOT}:\${REMOTE_ROOT}" \
  -v "\${REPO_ROOT}:\${REPO_ROOT}" \
  -w "\${REPO_ROOT}" \
  "\${IMAGE}" \
  python3 scripts/audit_rankstage_l2_atom_transformer_data.py \
    "\${audit_root_args[@]}" \
    --init-checkpoint "\${INIT_CHECKPOINT}" \
    --output-dir "\${AUDIT_ROOT}" \
    --run-name "\${RUN_NAME}_data_audit" \
    --candidate-k "\${CANDIDATE_K}" \
    --eval-batch-size 256 \
    --seed "\${SEED}" \
    --device cuda

echo "[audit_guard] \$(date -Is)"
python3 - <<'PY'
import json
import os
from pathlib import Path
ledger = json.loads((Path(os.environ['AUDIT_ROOT']) / 'rankstage_l2_s24_data_ledger.json').read_text())
def ndcg_delta(label):
    return ledger['banks'][label]['groups']['all']['qwen4_teacher_vs_m6e_atom']['ndcg@20']['mean_delta']
def rows(label):
    return ledger['banks'][label]['bank_summary']['kept_rows']
p15_delta = ndcg_delta('p15_train_all')
p12_delta = ndcg_delta('p12_validation_all')
ood_label = 'ood_holdout' if 'ood_holdout' in ledger['banks'] else 'ood_validation_all'
ood_delta = ndcg_delta(ood_label)
print(json.dumps({
    'p15_train_rows': rows('p15_train_all'),
    'p12_validation_rows': rows('p12_validation_all'),
    'ood_rows': rows(ood_label),
    'ood_label': ood_label,
    'qwen4_delta_ndcg20_vs_m6e': {
        'p15_train_all': p15_delta,
        ood_label: ood_delta,
        'p12_validation_all': p12_delta,
    },
}, sort_keys=True), flush=True)
if p15_delta <= 0.005:
    raise SystemExit(f'p15 train teacher signal too weak: {p15_delta:.6f}')
if os.environ.get('EXPERIMENT_MODE') == 'ood_adapt' and ood_delta <= -0.005:
    raise SystemExit(f'ood holdout teacher signal is negative: {ood_delta:.6f}')
PY

train_container="\${SESSION_NAME}_train"
train_container="\${train_container//[^A-Za-z0-9_]/_}"
docker rm -f "\${train_container}" >/dev/null 2>&1 || true
echo "[train] \$(date -Is)"
docker run --rm \
  --name "\${train_container}" \
  --gpus "device=0" \
  --shm-size 8g \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH="\${REPO_ROOT}/scripts:\${DIFFSAE_ROOT}/src" \
  -v "\${REMOTE_ROOT}:\${REMOTE_ROOT}" \
  -v "\${REPO_ROOT}:\${REPO_ROOT}" \
  -w "\${REPO_ROOT}" \
  "\${IMAGE}" \
  python3 scripts/train_rankstage_l2_atom_transformer_reranker.py \
    --train-root "\${TRAIN_ROOT_FOR_RUN}" \
    --eval-root "\${EVAL_ROOT_FOR_RUN}" \
    "\${test_root_args[@]}" \
    --init-checkpoint "\${INIT_CHECKPOINT}" \
    --output-dir "\${OUTPUT_ROOT}" \
    --run-name "\${RUN_NAME}" \
    --candidate-k "\${CANDIDATE_K}" \
    --steps "\${TRAIN_STEPS}" \
    --batch-size "\${TRAIN_BATCH_SIZE}" \
    --eval-batch-size "\${EVAL_BATCH_SIZE}" \
    --lr "\${LR}" \
    --weight-decay "\${WEIGHT_DECAY}" \
    --atom-dim "\${ATOM_DIM}" \
    --pool-topk "\${POOL_TOPK}" \
    --d-model "\${D_MODEL}" \
    --transformer-layers "\${TRANSFORMER_LAYERS}" \
    --transformer-heads "\${TRANSFORMER_HEADS}" \
    --transformer-ffn "\${TRANSFORMER_FFN}" \
    --dropout "\${DROPOUT}" \
    --base-bm25-weight "\${BASE_BM25_WEIGHT}" \
    --delta-activation "\${DELTA_ACTIVATION}" \
    --delta-scale "\${DELTA_SCALE}" \
    --loss-multi-ce "\${LOSS_MULTI_CE}" \
    --loss-teacher-kl "\${LOSS_TEACHER_KL}" \
    --loss-teacher-rank-pairwise "\${LOSS_TEACHER_RANK_PAIRWISE}" \
    --loss-m6e-noharm "\${LOSS_M6E_NOHARM}" \
    --loss-bm25-noharm "\${LOSS_BM25_NOHARM}" \
    --loss-original-noharm "\${LOSS_ORIGINAL_NOHARM}" \
    --loss-delta-l1 "\${LOSS_DELTA_L1}" \
    --selection-label head_model \
    --selection-metric ndcg@20 \
    --eval-every "\${EVAL_EVERY}" \
    --save-checkpoint-steps "\${SAVE_STEPS}" \
    --seed "\${SEED}" \
    --device cuda \
    --indexed-doc-bank

echo "==== RankStage-L2 atom transformer done \$(date -Is) ===="
EOF

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION_NAME}" "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started ${SESSION_NAME}"
echo "log=${LOG_PATH}"
echo "host_script=${HOST_SCRIPT}"
echo "output_root=${OUTPUT_ROOT}"
echo "data_root=${DATA_ROOT}"
