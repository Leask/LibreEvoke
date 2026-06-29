#!/usr/bin/env bash
set -Eeuo pipefail

# Build P2 leakage-safe missing-family candidate roots.
#
# This wrapper does not start training. It can wait for BEIR PPLX
# materialization to finish, then builds safe train/dev split roots, full-corpus
# simple_c6 rankings, candidate rows, combined Qa roots, and mix-replay roots.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
BEIR_ROOT="${BEIR_ROOT:-${REMOTE_ROOT}/data/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-${RUNS_ROOT}/m150-beir-full-pplx}"
QA_DATA_ROOT="${QA_DATA_ROOT:-${RUNS_ROOT}/ii42-qa-sparse-dot-first-v1/data}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-qa-p2-leakage-safe-missing-family-build-v1}"
CHECKPOINT="${CHECKPOINT:-${RUNS_ROOT}/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

DATASETS="${DATASETS:-trec-covid scidocs cqadupstack nq climate-fever}"
SESSION="${SESSION:-ii42_qa_p2_leakage_safe_missing_family_build_gpu0_v1}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

WAIT_FOR_MATERIALIZATION="${WAIT_FOR_MATERIALIZATION:-0}"
WAIT_POLL_SECONDS="${WAIT_POLL_SECONDS:-300}"
WAIT_TIMEOUT_SECONDS="${WAIT_TIMEOUT_SECONDS:-172800}"
INCLUDE_OFFICIAL_TRAIN_DEV="${INCLUDE_OFFICIAL_TRAIN_DEV:-0}"
MAX_TRAIN_QUERIES_PER_DATASET="${MAX_TRAIN_QUERIES_PER_DATASET:-512}"
MAX_DEV_QUERIES_PER_DATASET="${MAX_DEV_QUERIES_PER_DATASET:-128}"
TRAIN_FRAC="${TRAIN_FRAC:-0.80}"
DEV_FRAC="${DEV_FRAC:-0.20}"
RATIO_SPECS="${RATIO_SPECS:-r1_1:1}"
OLD_TRAIN_ROOT="${OLD_TRAIN_ROOT:-${QA_DATA_ROOT}/qa_train_root_v2}"
OLD_DEV_ROOT="${OLD_DEV_ROOT:-${QA_DATA_ROOT}/qa_dev_proxy_v2}"

CANDIDATE_K="${CANDIDATE_K:-100}"
SOURCE_TOP_K="${SOURCE_TOP_K:-100}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-96}"
DOC_FEATURE_K="${DOC_FEATURE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE:-2048}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE:-64}"
SEED="${SEED:-42625}"
FORCE="${FORCE:-0}"

remote_cmd=(
  env
  "REMOTE_ROOT=${REMOTE_ROOT}"
  "REPO_ROOT=${REPO_ROOT}"
  "DIFFSAE_DIR=${DIFFSAE_DIR}"
  "RUNS_ROOT=${RUNS_ROOT}"
  "BEIR_ROOT=${BEIR_ROOT}"
  "MATERIALIZED_ROOT=${MATERIALIZED_ROOT}"
  "QA_DATA_ROOT=${QA_DATA_ROOT}"
  "RUN_ROOT=${RUN_ROOT}"
  "CHECKPOINT=${CHECKPOINT}"
  "IMAGE=${IMAGE}"
  "DATASETS=${DATASETS}"
  "SESSION=${SESSION}"
  "LOG_ROOT=${LOG_ROOT}"
  "LOG_PATH=${LOG_PATH}"
  "HOST_SCRIPT=${HOST_SCRIPT}"
  "WAIT_FOR_MATERIALIZATION=${WAIT_FOR_MATERIALIZATION}"
  "WAIT_POLL_SECONDS=${WAIT_POLL_SECONDS}"
  "WAIT_TIMEOUT_SECONDS=${WAIT_TIMEOUT_SECONDS}"
  "INCLUDE_OFFICIAL_TRAIN_DEV=${INCLUDE_OFFICIAL_TRAIN_DEV}"
  "MAX_TRAIN_QUERIES_PER_DATASET=${MAX_TRAIN_QUERIES_PER_DATASET}"
  "MAX_DEV_QUERIES_PER_DATASET=${MAX_DEV_QUERIES_PER_DATASET}"
  "TRAIN_FRAC=${TRAIN_FRAC}"
  "DEV_FRAC=${DEV_FRAC}"
  "RATIO_SPECS=${RATIO_SPECS}"
  "OLD_TRAIN_ROOT=${OLD_TRAIN_ROOT}"
  "OLD_DEV_ROOT=${OLD_DEV_ROOT}"
  "CANDIDATE_K=${CANDIDATE_K}"
  "SOURCE_TOP_K=${SOURCE_TOP_K}"
  "QUERY_FEATURE_K=${QUERY_FEATURE_K}"
  "DOC_FEATURE_K=${DOC_FEATURE_K}"
  "MAX_DF_RATIO=${MAX_DF_RATIO}"
  "EVAL_DOC_BATCH_SIZE=${EVAL_DOC_BATCH_SIZE}"
  "EVAL_QUERY_BATCH_SIZE=${EVAL_QUERY_BATCH_SIZE}"
  "SEED=${SEED}"
  "FORCE=${FORCE}"
  bash -s
)
printf -v remote_command '%q ' "${remote_cmd[@]}"

ssh "${REMOTE_HOST}" "${remote_command}" <<'REMOTE'
set -Eeuo pipefail

mkdir -p "${LOG_ROOT}" "${RUN_ROOT}"
if tmux has-session -t "${SESSION}" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi
if [[ "${FORCE}" != "1" && -s "${RUN_ROOT}/p2_build_summary.json" ]]; then
  echo "completed output exists: ${RUN_ROOT}/p2_build_summary.json" >&2
  echo "set FORCE=1 to rerun" >&2
  exit 1
fi

for path in \
  "${CHECKPOINT}" \
  "${DIFFSAE_DIR}/src/diffsae/__init__.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_prepare_leakage_safe_missing_family_splits.py" \
  "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
  "${REPO_ROOT}/scripts/research_sae_checkpoint_scales.py" \
  "${REPO_ROOT}/scripts/research_sae_m130_build_pplx_candidate_rows.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_build_roots.py" \
  "${REPO_ROOT}/scripts/research_sae_qa_mix_replay_candidate_roots.py" \
  "${OLD_TRAIN_ROOT}/candidate_rows.jsonl" \
  "${OLD_DEV_ROOT}/candidate_rows.jsonl" \
  "${BEIR_ROOT}/SOURCE_DATA_DO_NOT_DELETE.md"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cat >"${HOST_SCRIPT}" <<'SCRIPT'
#!/usr/bin/env bash
set -Eeuo pipefail

cd "${REPO_ROOT}"
mkdir -p "${RUN_ROOT}"
cat >"${RUN_ROOT}/P2_LEAKAGE_SAFE_DO_NOT_DELETE.md" <<EOF
# QA P2 Leakage-Safe Missing-Family Build

This directory contains generated data roots for QA P2 leakage-safe
missing-family experiments.

- Root: ${RUN_ROOT}
- Materialized root: ${MATERIALIZED_ROOT}
- BEIR source root: ${BEIR_ROOT}
- Datasets: ${DATASETS}
- Checkpoint used for rankings: ${CHECKPOINT}
- GPU policy: GPU0 only
- Started: $(date -Is)

BEIR test qrels are reserved for evaluation only and are not used as training
labels in these train/dev roots.
EOF

echo "==== QA P2 leakage-safe missing-family build start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "run_root=${RUN_ROOT}"
echo "materialized_root=${MATERIALIZED_ROOT}"
echo "datasets=${DATASETS}"
echo "checkpoint=${CHECKPOINT}"
echo "ratio_specs=${RATIO_SPECS}"
echo "wait_for_materialization=${WAIT_FOR_MATERIALIZATION}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

materialization_ready() {
  local missing=0
  for dataset in ${DATASETS}; do
    for path in \
      "${MATERIALIZED_ROOT}/${dataset}/documents.jsonl" \
      "${MATERIALIZED_ROOT}/${dataset}/queries.jsonl"
    do
      if [[ ! -s "${path}" ]]; then
        echo "not ready: ${path}"
        missing=1
      fi
    done
    if [[ ! -e "${MATERIALIZED_ROOT}/${dataset}/.materialized_done" ]]; then
      echo "not ready: ${MATERIALIZED_ROOT}/${dataset}/.materialized_done"
      missing=1
    fi
  done
  return "${missing}"
}

if ! materialization_ready; then
  if [[ "${WAIT_FOR_MATERIALIZATION}" != "1" ]]; then
    echo "materialization is not complete; set WAIT_FOR_MATERIALIZATION=1 to wait" >&2
    exit 1
  fi
  start_epoch="$(date +%s)"
  while ! materialization_ready; do
    now_epoch="$(date +%s)"
    elapsed="$((now_epoch - start_epoch))"
    if (( elapsed > WAIT_TIMEOUT_SECONDS )); then
      echo "timed out waiting for materialization after ${elapsed}s" >&2
      exit 1
    fi
    echo "waiting for materialization elapsed_s=${elapsed} poll_s=${WAIT_POLL_SECONDS}"
    sleep "${WAIT_POLL_SECONDS}"
  done
fi

prepare_args=(
  --materialized-root "${MATERIALIZED_ROOT}"
  --beir-root "${BEIR_ROOT}"
  --output-root "${RUN_ROOT}/safe_source"
  --datasets ${DATASETS}
  --train-frac "${TRAIN_FRAC}"
  --dev-frac "${DEV_FRAC}"
  --seed "${SEED}"
  --max-train-queries-per-dataset "${MAX_TRAIN_QUERIES_PER_DATASET}"
  --max-dev-queries-per-dataset "${MAX_DEV_QUERIES_PER_DATASET}"
)
if [[ "${INCLUDE_OFFICIAL_TRAIN_DEV}" == "1" ]]; then
  prepare_args+=(--include-official-train-dev)
fi
python3 scripts/research_sae_qa_prepare_leakage_safe_missing_family_splits.py \
  "${prepare_args[@]}"

eval_split() {
  local dataset="$1"
  local split="$2"
  local split_root="${RUN_ROOT}/safe_source/splits/${dataset}/${split}"
  local output_dir="${split_root}/eval_simple_c6"
  local rankings="${output_dir}/m110_full_corpus_rankings.jsonl"
  if [[ -s "${rankings}" && "${FORCE}" != "1" ]]; then
    echo "skip existing rankings ${rankings}"
    return
  fi
  local container="${SESSION}_eval_${dataset}_${split}"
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
    bash -lc "
set -Eeuo pipefail
read SAE_WEIGHT BM25_WEIGHT < <(
  python3 scripts/research_sae_checkpoint_scales.py '${CHECKPOINT}'
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
  --corpus-root '${split_root}' \
  --checkpoint '${CHECKPOINT}' \
  --output-dir '${output_dir}' \
  --write-rankings \
  --bm25-cache '${MATERIALIZED_ROOT}/${dataset}/bm25_index_cache.pkl' \
  --score-fusion-sae-weight \"\$SAE_WEIGHT\" \
  --score-fusion-bm25-weight \"\$BM25_WEIGHT\" \
  --doc-active-k '${DOC_FEATURE_K}' \
  --query-active-k '${QUERY_FEATURE_K}' \
  --max-df-ratio '${MAX_DF_RATIO}' \
  --query-batch-size '${EVAL_QUERY_BATCH_SIZE}' \
  --doc-batch-size '${EVAL_DOC_BATCH_SIZE}' \
  --device cuda
"
}

build_candidate_root() {
  local dataset="$1"
  local split="$2"
  local split_root="${RUN_ROOT}/safe_source/splits/${dataset}/${split}"
  local rankings="${split_root}/eval_simple_c6/m110_full_corpus_rankings.jsonl"
  local output_root="${RUN_ROOT}/candidate_roots/${dataset}/${split}"
  if [[ -s "${output_root}/candidate_rows.jsonl" && "${FORCE}" != "1" ]]; then
    echo "skip existing candidate root ${output_root}"
    return
  fi
  python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \
    --embedding-root "${split_root}" \
    --rankings "${rankings}" \
    --output-root "${output_root}" \
    --candidate-k "${CANDIDATE_K}" \
    --source-top-k "${SOURCE_TOP_K}" \
    --seed "${SEED}" \
    --split "${split}" \
    --source-family "qa_p2_leakage_safe:${dataset}:${split}" \
    --teacher-dense-weight 0.0 \
    --teacher-fusion-rank-weight 0.0 \
    --teacher-bm25-sae-rank-weight 1.0 \
    --teacher-sae-rank-weight 0.25 \
    --row-weight-default 1.0 \
    --row-weight-bm25-sae-hit 1.0 \
    --row-weight-dense-miss 1.5 \
    --row-weight-score-low 1.2 \
    --row-weight-not-retrieved 2.0 \
    --keep-hard-negative-order
  cat >"${output_root}/TRAINING_DATA_DO_NOT_DELETE.md" <<EOF
# QA P2 Candidate Root: Do Not Delete

Dataset: ${dataset}
Split: ${split}
Root: ${output_root}
Source split root: ${split_root}

This is generated training/evaluation data for QA P2 leakage-safe
missing-family experiments. BEIR test qrels are not used as training labels.
EOF
}

for dataset in ${DATASETS}; do
  for split in train dev; do
    eval_split "${dataset}" "${split}"
    build_candidate_root "${dataset}" "${split}"
  done
done

combine_args=(
  --output-root "${RUN_ROOT}/combined"
  --root-version p2safe
  --no-default-roots
  --force
)
for dataset in ${DATASETS}; do
  combine_args+=(
    --train-root "${dataset}=${RUN_ROOT}/candidate_roots/${dataset}/train"
    --dev-root "${dataset}=${RUN_ROOT}/candidate_roots/${dataset}/dev"
  )
done
python3 scripts/research_sae_qa_build_roots.py "${combine_args[@]}"

new_train_root="${RUN_ROOT}/combined/data/qa_train_root_p2safe"
new_dev_root="${RUN_ROOT}/combined/data/qa_dev_proxy_p2safe"

build_mix_root() {
  local label="$1"
  local old_rows_per_new="$2"
  local split="$3"
  local new_root="$4"
  local old_root="$5"
  local output_root="$6"
  if [[ -s "${output_root}/mix_replay_summary.json" && "${FORCE}" != "1" ]]; then
    echo "skip existing mix root ${output_root}"
    return
  fi
  python3 scripts/research_sae_qa_mix_replay_candidate_roots.py \
    --new-root "${new_root}" \
    --old-root "${old_root}" \
    --output-root "${output_root}" \
    --old-rows-per-new "${old_rows_per_new}" \
    --seed "${SEED}" \
    --split "${split}" \
    --new-source-prefix "p2_safe_new" \
    --old-source-prefix "p2_safe_replay" \
    --note "P2 leakage-safe missing-family mix replay ${label} ${split}"
}

for spec in ${RATIO_SPECS}; do
  label="${spec%%:*}"
  ratio="${spec#*:}"
  build_mix_root "${label}" "${ratio}" train "${new_train_root}" "${OLD_TRAIN_ROOT}" "${RUN_ROOT}/data/${label}/train"
  build_mix_root "${label}" "${ratio}" dev "${new_dev_root}" "${OLD_DEV_ROOT}" "${RUN_ROOT}/data/${label}/dev"
done

python3 - <<PY
import json
from pathlib import Path
root = Path("${RUN_ROOT}")
summary = {
    "candidate_root": str(root / "candidate_roots"),
    "combined_dev_root": "${new_dev_root}",
    "combined_train_root": "${new_train_root}",
    "datasets": "${DATASETS}".split(),
    "mix_data_root": str(root / "data"),
    "ratio_specs": "${RATIO_SPECS}",
    "run_root": str(root),
    "safe_source_summary": str(root / "safe_source" / "leakage_safe_split_summary.json"),
    "test_qrels_used_for_training": False,
    "training_command_hint": (
        "TRAIN_ROOT=${RUN_ROOT}/data/r1_1/train "
        "DEV_ROOT=${RUN_ROOT}/data/r1_1/dev "
        "MISSING_DEV_ROOT=${RUN_ROOT}/combined/data/qa_dev_proxy_p2safe "
        "RUN_ROOT=${RUNS_ROOT}/ii42-qa-p2-anchored-noharm-smoke-v1 "
        "SESSION=ii42_qa_p2_anchored_noharm_smoke_gpu0_v1 "
        "VARIANT_SPECS='tpos02_rank005:0.0:0.05:0.20:0.0:0.0:2.0e-6:250' "
        "bash scripts/run_qa_anchored_noharm_smoke_gpu0_remote.sh"
    ),
}
(root / "p2_build_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\\n",
    encoding="utf-8",
)
print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
PY

echo "==== QA P2 leakage-safe missing-family build done $(date -Is) ===="
SCRIPT

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" "env REMOTE_ROOT='${REMOTE_ROOT}' REPO_ROOT='${REPO_ROOT}' DIFFSAE_DIR='${DIFFSAE_DIR}' RUNS_ROOT='${RUNS_ROOT}' BEIR_ROOT='${BEIR_ROOT}' MATERIALIZED_ROOT='${MATERIALIZED_ROOT}' QA_DATA_ROOT='${QA_DATA_ROOT}' RUN_ROOT='${RUN_ROOT}' CHECKPOINT='${CHECKPOINT}' IMAGE='${IMAGE}' DATASETS='${DATASETS}' SESSION='${SESSION}' WAIT_FOR_MATERIALIZATION='${WAIT_FOR_MATERIALIZATION}' WAIT_POLL_SECONDS='${WAIT_POLL_SECONDS}' WAIT_TIMEOUT_SECONDS='${WAIT_TIMEOUT_SECONDS}' INCLUDE_OFFICIAL_TRAIN_DEV='${INCLUDE_OFFICIAL_TRAIN_DEV}' MAX_TRAIN_QUERIES_PER_DATASET='${MAX_TRAIN_QUERIES_PER_DATASET}' MAX_DEV_QUERIES_PER_DATASET='${MAX_DEV_QUERIES_PER_DATASET}' TRAIN_FRAC='${TRAIN_FRAC}' DEV_FRAC='${DEV_FRAC}' RATIO_SPECS='${RATIO_SPECS}' OLD_TRAIN_ROOT='${OLD_TRAIN_ROOT}' OLD_DEV_ROOT='${OLD_DEV_ROOT}' CANDIDATE_K='${CANDIDATE_K}' SOURCE_TOP_K='${SOURCE_TOP_K}' QUERY_FEATURE_K='${QUERY_FEATURE_K}' DOC_FEATURE_K='${DOC_FEATURE_K}' MAX_DF_RATIO='${MAX_DF_RATIO}' EVAL_DOC_BATCH_SIZE='${EVAL_DOC_BATCH_SIZE}' EVAL_QUERY_BATCH_SIZE='${EVAL_QUERY_BATCH_SIZE}' SEED='${SEED}' FORCE='${FORCE}' '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"
echo "started ${SESSION}"
echo "pid=$(tmux list-panes -t "${SESSION}" -F "#{pane_pid}")"
echo "log=${LOG_PATH}"
echo "output=${RUN_ROOT}"
echo "host_script=${HOST_SCRIPT}"
REMOTE
