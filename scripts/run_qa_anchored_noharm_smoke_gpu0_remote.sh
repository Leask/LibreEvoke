#!/usr/bin/env bash
set -Eeuo pipefail

# Anchored no-harm smoke for Qa continuation.
#
# This intentionally avoids adapter/residual complexity. It tests whether a
# frozen simple_c6 teacher can constrain a short missing-family mix continuation
# enough to avoid qa_heldout regression.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
MIX_RUN_ROOT="${MIX_RUN_ROOT:-${RUNS_ROOT}/ii42-qa-missing-family-mix-replay-smoke-v1}"
MECHANISM_DATA_ROOT="${MECHANISM_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-missing-family-mechanism-smoke-v1/data}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-qa-anchored-noharm-smoke-v1}"
CHECKPOINT="${CHECKPOINT:-${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt}"
TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT:-${CHECKPOINT}}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

TRAIN_ROOT="${TRAIN_ROOT:-${MIX_RUN_ROOT}/data/r1_1/train}"
DEV_ROOT="${DEV_ROOT:-${MIX_RUN_ROOT}/data/r1_1/dev}"
QA_DEV_ROOT="${QA_DEV_ROOT:-${QA_DATA_ROOT}/qa_dev_proxy_v2}"
QA_HELDOUT_ROOT="${QA_HELDOUT_ROOT:-${QA_DATA_ROOT}/qa_heldout_fullcorpus_proxy_v2}"
MISSING_DEV_ROOT="${MISSING_DEV_ROOT:-${MECHANISM_DATA_ROOT}/candidate_roots/dev}"

# label:teacher_kl:teacher_rank:teacher_positive:final_bm25_noharm:sae_bm25_noharm:lr:steps
VARIANT_SPECS="${VARIANT_SPECS:-tkl02:0.20:0.0:0.0:0.0:0.0:2.0e-6:250}"

SESSION="${SESSION:-ii42_qa_anchored_noharm_smoke_gpu0_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-50}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-100,250}"
CANDIDATE_K="${CANDIDATE_K:-100}"
QA_CANDIDATE_K="${QA_CANDIDATE_K:-160}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-96}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
SEED="${SEED:-42625}"
DISTILL_TEMPERATURE="${DISTILL_TEMPERATURE:-1.0}"
TEACHER_POSITIVE_K="${TEACHER_POSITIVE_K:-1}"
TEACHER_POSITIVE_TEMPERATURE="${TEACHER_POSITIVE_TEMPERATURE:-0.2}"
TEACHER_RANK_POSITIVE_K="${TEACHER_RANK_POSITIVE_K:-8}"
TEACHER_RANK_NEGATIVE_K="${TEACHER_RANK_NEGATIVE_K:-32}"
TEACHER_RANK_MARGIN="${TEACHER_RANK_MARGIN:-0.0}"
BM25_NOHARM_MIN_POSITIVE="${BM25_NOHARM_MIN_POSITIVE:-0.75}"
BM25_NOHARM_MARGIN="${BM25_NOHARM_MARGIN:-0.05}"
BM25_NOHARM_TOP_NEGATIVES="${BM25_NOHARM_TOP_NEGATIVES:-16}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${RUN_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${RUN_ROOT}/anchored_noharm_summary.json'"; then
    echo "completed output exists: ${RUN_ROOT}/anchored_noharm_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_m130_bm25sae_stage_b_train.py" \
  "${REPO_ROOT}/scripts/research_sae_q2_eval_checkpoint_groups.py" \
  "${CHECKPOINT}" \
  "${TEACHER_CHECKPOINT}" \
  "${TRAIN_ROOT}/candidate_rows.jsonl" \
  "${DEV_ROOT}/candidate_rows.jsonl" \
  "${QA_DEV_ROOT}/candidate_rows.jsonl" \
  "${QA_HELDOUT_ROOT}/candidate_rows.jsonl" \
  "${MISSING_DEV_ROOT}/candidate_rows.jsonl"
do
  if ! ssh "${REMOTE_HOST}" "test -s '${path}'"; then
    echo "missing remote input: ${path}" >&2
    exit 1
  fi
done

HOST_SCRIPT_CONTENT=$(cat <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

echo "==== QA anchored no-harm smoke start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "run_root=${RUN_ROOT}"
echo "checkpoint=${CHECKPOINT}"
echo "teacher_checkpoint=${TEACHER_CHECKPOINT}"
echo "train_root=${TRAIN_ROOT}"
echo "dev_root=${DEV_ROOT}"
echo "qa_dev_root=${QA_DEV_ROOT}"
echo "qa_heldout_root=${QA_HELDOUT_ROOT}"
echo "missing_dev_root=${MISSING_DEV_ROOT}"
echo "variant_specs=${VARIANT_SPECS}"
echo "batch=${TRAIN_BATCH_SIZE} eval_every=${TRAIN_EVAL_EVERY} save_steps=${TRAIN_SAVE_STEPS}"
echo "candidate_k=${CANDIDATE_K} qa_candidate_k=${QA_CANDIDATE_K} qk=${QUERY_FEATURE_K} dk=${DOC_FEATURE_K}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

mkdir -p "${RUN_ROOT}/eval_candidate"
cat >"${RUN_ROOT}/ANCHORED_NOHARM_SMOKE_DO_NOT_DELETE.md" <<'EOF'
# QA Anchored No-Harm Smoke

This directory contains short continuation checkpoints and evaluation outputs
for testing teacher-anchored no-harm training. The source mix root uses the
diagnostic missing-family mechanism split plus old QA replay, so these
checkpoints are diagnostic only unless a later split audit promotes the data.

Do not delete while Qa no-harm analysis is active.
EOF

eval_candidate_checkpoint() {
  local checkpoint="$1"
  local candidate_root="$2"
  local output="$3"
  local candidate_k="$4"
  local profile="$5"
  shift 5
  local include_args=("$@")
  if [[ -s "${output}" && "${FORCE}" != "1" ]]; then
    echo "skip existing candidate eval ${output}"
    return
  fi
  local container="${SESSION}_eval_${profile}"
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
    python3 scripts/research_sae_q2_eval_checkpoint_groups.py \
      --candidate-root "${candidate_root}" \
      --checkpoint "${checkpoint}" \
      --output "${output}" \
      --candidate-k "${candidate_k}" \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      --device cuda \
      --matmul-precision high \
      --indexed-doc-bank \
      --profile-name "${profile}" \
      "${include_args[@]}"
}

train_variant() {
  local label="$1"
  local teacher_kl="$2"
  local teacher_rank="$3"
  local teacher_positive="$4"
  local final_bm25_noharm="$5"
  local sae_bm25_noharm="$6"
  local lr="$7"
  local steps="$8"
  local output_dir="${RUN_ROOT}/train_${label}"
  if [[ -s "${output_dir}/bm25sae_stageb_best.pt" && "${FORCE}" != "1" ]]; then
    echo "skip existing train ${label}: ${output_dir}"
    return
  fi
  local container="${SESSION}_train_${label}"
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
    python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
      --train-root "${TRAIN_ROOT}" \
      --eval-root "${DEV_ROOT}" \
      --init-checkpoint "${CHECKPOINT}" \
      --teacher-checkpoint "${TEACHER_CHECKPOINT}" \
      --teacher-query-feature-k "${QUERY_FEATURE_K}" \
      --teacher-doc-feature-k "${DOC_FEATURE_K}" \
      --run-name "ii42-qa-anchored-noharm-${label}-v1" \
      --checkpoint-id "ii42-qa-anchored-noharm-${label}-v1" \
      --output-dir "${output_dir}" \
      --candidate-k "${CANDIDATE_K}" \
      --n-features 16384 \
      --feature-k "${DOC_FEATURE_K}" \
      --query-feature-k "${QUERY_FEATURE_K}" \
      --doc-feature-k "${DOC_FEATURE_K}" \
      --steps "${steps}" \
      --st-after 1 \
      --batch-size "${TRAIN_BATCH_SIZE}" \
      --eval-batch-size "${EVAL_BATCH_SIZE}" \
      --lr "${lr}" \
      --device cuda \
      --amp-dtype bf16 \
      --matmul-precision high \
      --optimizer-fused auto \
      --torch-compile off \
      --fusion-normalize-sae \
      --freeze-fusion-scales \
      --initial-sae-scale 1.0 \
      --initial-bm25-scale 0.45 \
      --fusion-bm25-mode additive \
      --primary-loss-score final \
      --selection-score final \
      --sae-score-mode sparse_dot \
      --sparse-dot-idf-mode none \
      --sparse-dot-idf-gamma 0.0 \
      --latent-bm25-idf-source auto \
      --loss-recall 0.0 \
      --loss-single-ce 0.0 \
      --loss-multi-ce 1.0 \
      --loss-teacher-kl "${teacher_kl}" \
      --loss-teacher-rank-pairwise "${teacher_rank}" \
      --loss-teacher-positive-ce "${teacher_positive}" \
      --loss-row-pairwise-preference 0.0 \
      --loss-old-only-pairwise 0.0 \
      --loss-complement 0.0 \
      --loss-final-hard-pairwise 0.0 \
      --loss-sae-hard-pairwise 0.0 \
      --loss-final-graded-pairwise 0.0 \
      --loss-sae-graded-pairwise 0.0 \
      --loss-final-bm25-noharm "${final_bm25_noharm}" \
      --loss-sae-bm25-noharm "${sae_bm25_noharm}" \
      --bm25-noharm-min-positive "${BM25_NOHARM_MIN_POSITIVE}" \
      --bm25-noharm-margin "${BM25_NOHARM_MARGIN}" \
      --bm25-noharm-top-negatives "${BM25_NOHARM_TOP_NEGATIVES}" \
      --teacher-rank-positive-k "${TEACHER_RANK_POSITIVE_K}" \
      --teacher-rank-negative-k "${TEACHER_RANK_NEGATIVE_K}" \
      --teacher-rank-margin "${TEACHER_RANK_MARGIN}" \
      --teacher-positive-k "${TEACHER_POSITIVE_K}" \
      --teacher-positive-temperature "${TEACHER_POSITIVE_TEMPERATURE}" \
      --distill-temperature "${DISTILL_TEMPERATURE}" \
      --loss-reconstruction 0.0 \
      --loss-k-budget 0.0 \
      --loss-scale-regularization 0.0 \
      --loss-high-df-regularization 0.0 \
      --selection-hit-k 20 \
      --selection-hit-weight 1.3 \
      --selection-mrr-weight 0.8 \
      --selection-scale-drift-weight 0.0 \
      --eval-every "${TRAIN_EVAL_EVERY}" \
      --save-checkpoint-steps "${TRAIN_SAVE_STEPS}" \
      --no-initial-eval \
      --seed "${SEED}" \
      --indexed-doc-bank \
      --checkpoint-prefix bm25sae_stageb \
      --summary-filename bm25sae_stageb_summary.json \
      --checkpoint-stage qa_anchored_noharm_smoke \
      --lineage "simple_c6 continuation with frozen simple_c6 teacher anchor; diagnostic only" \
      --experiment-stage "Qa-anchored-noharm-smoke" \
      --stage-b-rows-label "anchored-noharm-${label}"
}

eval_all_surfaces() {
  local label="$1"
  local checkpoint_label="$2"
  local checkpoint="$3"
  eval_candidate_checkpoint "${checkpoint}" "${QA_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_${checkpoint_label}_qa_dev.json" "${QA_CANDIDATE_K}" "${label}_${checkpoint_label}_qa_dev" --include-substring family:
  eval_candidate_checkpoint "${checkpoint}" "${QA_HELDOUT_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_${checkpoint_label}_qa_heldout.json" "${QA_CANDIDATE_K}" "${label}_${checkpoint_label}_qa_heldout" --include-substring family:
  eval_candidate_checkpoint "${checkpoint}" "${MISSING_DEV_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_${checkpoint_label}_missing_dev.json" "${CANDIDATE_K}" "${label}_${checkpoint_label}_missing_dev"
  eval_candidate_checkpoint "${checkpoint}" "${DEV_ROOT}" "${RUN_ROOT}/eval_candidate/${label}_${checkpoint_label}_mix_dev.json" "${CANDIDATE_K}" "${label}_${checkpoint_label}_mix_dev" --include-substring mix_new --include-substring mix_replay
}

eval_all_surfaces "simple_c6" "base" "${CHECKPOINT}"

for spec in ${VARIANT_SPECS}; do
  IFS=':' read -r label teacher_kl teacher_rank teacher_positive final_bm25_noharm sae_bm25_noharm lr steps <<<"${spec}"
  if [[ -z "${label}" || -z "${steps}" ]]; then
    echo "bad variant spec: ${spec}" >&2
    exit 1
  fi
  train_variant "${label}" "${teacher_kl}" "${teacher_rank}" "${teacher_positive}" "${final_bm25_noharm}" "${sae_bm25_noharm}" "${lr}" "${steps}"
  for checkpoint_label in best step100 step250; do
    checkpoint_path="${RUN_ROOT}/train_${label}/bm25sae_stageb_${checkpoint_label}.pt"
    if [[ "${checkpoint_label}" == "best" ]]; then
      checkpoint_path="${RUN_ROOT}/train_${label}/bm25sae_stageb_best.pt"
    fi
    if [[ -s "${checkpoint_path}" ]]; then
      eval_all_surfaces "${label}" "${checkpoint_label}" "${checkpoint_path}"
    else
      echo "skip missing checkpoint ${checkpoint_path}"
    fi
  done
done

python3 - <<'PY'
import json
import os
from pathlib import Path

run_root = Path(os.environ['RUN_ROOT'])
eval_root = run_root / 'eval_candidate'
metrics = ['mrr@10', 'mrr@20', 'hit@10', 'hit@20']
surfaces = ['sae_model', 'bm25_sae_model']

def load(name: str) -> dict:
    return json.loads((eval_root / name).read_text(encoding='utf-8'))['groups']['all']

def delta(current: dict, base: dict) -> dict:
    out = {}
    for surface in surfaces:
        out[surface] = {
            metric: float(current[surface][metric]) - float(base[surface][metric])
            for metric in metrics
        }
    return out

base = {
    'qa_dev': load('simple_c6_base_qa_dev.json'),
    'qa_heldout': load('simple_c6_base_qa_heldout.json'),
    'missing_dev': load('simple_c6_base_missing_dev.json'),
    'mix_dev': load('simple_c6_base_mix_dev.json'),
}

report = {
    'checkpoint_baseline': os.environ['CHECKPOINT'],
    'teacher_checkpoint': os.environ['TEACHER_CHECKPOINT'],
    'train_root': os.environ['TRAIN_ROOT'],
    'dev_root': os.environ['DEV_ROOT'],
    'variant_specs': os.environ['VARIANT_SPECS'].split(),
    'variants': {},
}

for spec in report['variant_specs']:
    label = spec.split(':', 1)[0]
    entry = {'checkpoints': {}}
    for checkpoint_label in ['best', 'step100', 'step250']:
        names = {
            'qa_dev': f'{label}_{checkpoint_label}_qa_dev.json',
            'qa_heldout': f'{label}_{checkpoint_label}_qa_heldout.json',
            'missing_dev': f'{label}_{checkpoint_label}_missing_dev.json',
            'mix_dev': f'{label}_{checkpoint_label}_mix_dev.json',
        }
        if not all((eval_root / name).is_file() for name in names.values()):
            continue
        ckpt = {}
        for surface_name, file_name in names.items():
            ckpt[f'{surface_name}_delta'] = delta(load(file_name), base[surface_name])
        hard_gate = (
            ckpt['qa_heldout_delta']['bm25_sae_model']['mrr@20'] >= -0.0005
            and ckpt['qa_heldout_delta']['sae_model']['mrr@20'] >= -0.0020
            and ckpt['qa_heldout_delta']['bm25_sae_model']['hit@20'] >= -0.0010
        )
        target_gate = ckpt['missing_dev_delta']['bm25_sae_model']['mrr@20'] > 0.0
        ckpt['promotion_gate_v2'] = {
            'hard_gate': hard_gate,
            'target_gate': target_gate,
            'pass': hard_gate and target_gate,
        }
        entry['checkpoints'][checkpoint_label] = ckpt
    report['variants'][label] = entry

summary_path = run_root / 'anchored_noharm_summary.json'
summary_path.write_text(
    json.dumps(report, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps({'summary': str(summary_path), 'variants': sorted(report['variants'])}, sort_keys=True))
PY

echo "==== QA anchored no-harm smoke done $(date -Is) ===="
SCRIPT
)

printf '%s\n' "${HOST_SCRIPT_CONTENT}" | ssh "${REMOTE_HOST}" "cat > '${HOST_SCRIPT}' && chmod +x '${HOST_SCRIPT}'"

remote_cmd=(
  env
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "DIFFSAE_DIR=${DIFFSAE_DIR}"
  "RUNS_ROOT=${RUNS_ROOT}"
  "QA_DATA_ROOT=${QA_DATA_ROOT}"
  "MIX_RUN_ROOT=${MIX_RUN_ROOT}"
  "MECHANISM_DATA_ROOT=${MECHANISM_DATA_ROOT}"
  "RUN_ROOT=${RUN_ROOT}"
  "CHECKPOINT=${CHECKPOINT}"
  "TEACHER_CHECKPOINT=${TEACHER_CHECKPOINT}"
  "IMAGE=${IMAGE}"
  "TRAIN_ROOT=${TRAIN_ROOT}"
  "DEV_ROOT=${DEV_ROOT}"
  "QA_DEV_ROOT=${QA_DEV_ROOT}"
  "QA_HELDOUT_ROOT=${QA_HELDOUT_ROOT}"
  "MISSING_DEV_ROOT=${MISSING_DEV_ROOT}"
  "VARIANT_SPECS=${VARIANT_SPECS}"
  "SESSION=${SESSION}"
  "FORCE=${FORCE}"
  "TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}"
  "TRAIN_EVAL_EVERY=${TRAIN_EVAL_EVERY}"
  "TRAIN_SAVE_STEPS=${TRAIN_SAVE_STEPS}"
  "CANDIDATE_K=${CANDIDATE_K}"
  "QA_CANDIDATE_K=${QA_CANDIDATE_K}"
  "QUERY_FEATURE_K=${QUERY_FEATURE_K}"
  "DOC_FEATURE_K=${DOC_FEATURE_K}"
  "EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE}"
  "SEED=${SEED}"
  "DISTILL_TEMPERATURE=${DISTILL_TEMPERATURE}"
  "TEACHER_POSITIVE_K=${TEACHER_POSITIVE_K}"
  "TEACHER_POSITIVE_TEMPERATURE=${TEACHER_POSITIVE_TEMPERATURE}"
  "TEACHER_RANK_POSITIVE_K=${TEACHER_RANK_POSITIVE_K}"
  "TEACHER_RANK_NEGATIVE_K=${TEACHER_RANK_NEGATIVE_K}"
  "TEACHER_RANK_MARGIN=${TEACHER_RANK_MARGIN}"
  "BM25_NOHARM_MIN_POSITIVE=${BM25_NOHARM_MIN_POSITIVE}"
  "BM25_NOHARM_MARGIN=${BM25_NOHARM_MARGIN}"
  "BM25_NOHARM_TOP_NEGATIVES=${BM25_NOHARM_TOP_NEGATIVES}"
  bash "${HOST_SCRIPT}"
)
printf -v tmux_command '%q ' "${remote_cmd[@]}"
tmux_command="${tmux_command}2>&1 | tee $(printf '%q' "${LOG_PATH}")"

ssh "${REMOTE_HOST}" "tmux new-session -d -s '${SESSION}' ${tmux_command@Q}"
PID="$(ssh "${REMOTE_HOST}" "tmux list-panes -t '${SESSION}' -F '#{pane_pid}' | head -n 1")"
echo "started ${SESSION}"
echo "pid=${PID}"
echo "log=${LOG_PATH}"
echo "output=${RUN_ROOT}"
echo "host_script=${HOST_SCRIPT}"
