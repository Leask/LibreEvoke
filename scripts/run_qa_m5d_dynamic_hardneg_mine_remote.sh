#!/usr/bin/env bash
set -Eeuo pipefail

# Build M5d offline dynamic hard-negative root on remote GPU0.

REMOTE_HOST="${REMOTE_HOST:-100.86.174.112}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
LOG_ROOT="${LOG_ROOT:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

BASE_ROOT="${BASE_ROOT:-${RUNS_ROOT}/ii42-qa-m2a-noharm-repair-v1/data/m2a_noharm_repair/train_weighted}"
TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT:-${RUNS_ROOT}/ii42-qa-m5b-recall-memory-fromzero-q128d256-b10000-v1/bm25sae_stagea_step9000.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUNS_ROOT}/ii42-qa-m5d-dynamic-hardneg-v1/data/train_weighted}"

SESSION="${SESSION:-ii42_qa_m5d_dynamic_hardneg_mine_gpu0_v1}"
LOG_PATH="${LOG_PATH:-${LOG_ROOT}/${SESSION}.log}"
HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT}/${SESSION}.host.sh}"

MAX_MEMORY_ROWS="${MAX_MEMORY_ROWS:-16000}"
MIN_TEACHER_POSITIVE_RANK="${MIN_TEACHER_POSITIVE_RANK:-0}"
MAX_TEACHER_POSITIVE_RANK="${MAX_TEACHER_POSITIVE_RANK:-0}"
REQUIRE_TEACHER_MISS_BOUNDARY="${REQUIRE_TEACHER_MISS_BOUNDARY:-0}"
MAX_MEMORY_ROWS_PER_FAMILY="${MAX_MEMORY_ROWS_PER_FAMILY:-0}"
MAX_PAIRS_PER_ROW="${MAX_PAIRS_PER_ROW:-6}"
MAX_TEACHER_MARGIN="${MAX_TEACHER_MARGIN:-6.0}"
MEMORY_ROW_WEIGHT="${MEMORY_ROW_WEIGHT:-3.0}"
SCORE_FAMILY="${SCORE_FAMILY:-sae}"
NOTE="${NOTE:-M5d_offline_dynamic_hardneg_from_M5b_step9000_train_root_only}"
FORCE="${FORCE:-0}"

ssh "${REMOTE_HOST}" "mkdir -p '${LOG_ROOT}' '${OUTPUT_ROOT}'"

if ssh "${REMOTE_HOST}" "tmux has-session -t '${SESSION}'" >/dev/null 2>&1; then
  echo "tmux session already exists: ${SESSION}" >&2
  echo "log=${LOG_PATH}" >&2
  exit 1
fi

if [[ "${FORCE}" != "1" ]]; then
  if ssh "${REMOTE_HOST}" "test -s '${OUTPUT_ROOT}/recall_memory_summary.json'"; then
    echo "completed output exists: ${OUTPUT_ROOT}/recall_memory_summary.json" >&2
    echo "set FORCE=1 to rerun" >&2
    exit 1
  fi
fi

for path in \
  "${REPO_ROOT}/scripts/research_sae_qa_build_recall_memory_root.py" \
  "${BASE_ROOT}/candidate_rows.jsonl" \
  "${BASE_ROOT}/documents.jsonl" \
  "${BASE_ROOT}/queries.jsonl" \
  "${TEACHER_CHECKPOINT}"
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
  BASE_ROOT="${BASE_ROOT}" \
  TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT}" \
  OUTPUT_ROOT="${OUTPUT_ROOT}" \
  IMAGE="${IMAGE}" \
  SESSION="${SESSION}" \
  LOG_PATH="${LOG_PATH}" \
  HOST_SCRIPT="${HOST_SCRIPT}" \
  MAX_MEMORY_ROWS="${MAX_MEMORY_ROWS}" \
  MIN_TEACHER_POSITIVE_RANK="${MIN_TEACHER_POSITIVE_RANK}" \
  MAX_TEACHER_POSITIVE_RANK="${MAX_TEACHER_POSITIVE_RANK}" \
  REQUIRE_TEACHER_MISS_BOUNDARY="${REQUIRE_TEACHER_MISS_BOUNDARY}" \
  MAX_MEMORY_ROWS_PER_FAMILY="${MAX_MEMORY_ROWS_PER_FAMILY}" \
  MAX_PAIRS_PER_ROW="${MAX_PAIRS_PER_ROW}" \
  MAX_TEACHER_MARGIN="${MAX_TEACHER_MARGIN}" \
  MEMORY_ROW_WEIGHT="${MEMORY_ROW_WEIGHT}" \
  SCORE_FAMILY="${SCORE_FAMILY}" \
  NOTE="${NOTE}" \
  FORCE="${FORCE}" \
  bash -s <<'REMOTE'
set -Eeuo pipefail

{
  printf '#!/usr/bin/env bash\n'
  printf 'set -Eeuo pipefail\n\n'
  for name in \
    REMOTE_ROOT REPO_ROOT DIFFSAE_DIR BASE_ROOT TEACHER_CHECKPOINT \
    OUTPUT_ROOT IMAGE SESSION MAX_MEMORY_ROWS MIN_TEACHER_POSITIVE_RANK \
    MAX_TEACHER_POSITIVE_RANK REQUIRE_TEACHER_MISS_BOUNDARY \
    MAX_MEMORY_ROWS_PER_FAMILY MAX_PAIRS_PER_ROW MAX_TEACHER_MARGIN \
    MEMORY_ROW_WEIGHT SCORE_FAMILY NOTE FORCE
  do
    printf '%s=%q\n' "${name}" "${!name}"
  done
  cat <<'SCRIPT'

echo "==== QA M5d dynamic-hardneg mine start $(date -Is) ===="
echo "repo=${REPO_ROOT}"
echo "base_root=${BASE_ROOT}"
echo "teacher_checkpoint=${TEACHER_CHECKPOINT}"
echo "output_root=${OUTPUT_ROOT}"
echo "include_teacher_misses=1"
echo "max_memory_rows=${MAX_MEMORY_ROWS}"
echo "min_teacher_positive_rank=${MIN_TEACHER_POSITIVE_RANK}"
echo "max_teacher_positive_rank=${MAX_TEACHER_POSITIVE_RANK}"
echo "require_teacher_miss_boundary=${REQUIRE_TEACHER_MISS_BOUNDARY}"
echo "max_memory_rows_per_family=${MAX_MEMORY_ROWS_PER_FAMILY}"
echo "max_pairs_per_row=${MAX_PAIRS_PER_ROW}"
echo "max_teacher_margin=${MAX_TEACHER_MARGIN}"
echo "memory_row_weight=${MEMORY_ROW_WEIGHT}"
echo "score_family=${SCORE_FAMILY}"
echo "gpu_policy=GPU0 only via docker --gpus device=0 and CUDA_VISIBLE_DEVICES=0"

if [[ "${FORCE}" == "1" ]]; then
  rm -f "${OUTPUT_ROOT}/recall_memory_summary.json"
fi

FILTER_ARGS=()
if [[ "${MIN_TEACHER_POSITIVE_RANK}" != "0" ]]; then
  FILTER_ARGS+=(--min-teacher-positive-rank "${MIN_TEACHER_POSITIVE_RANK}")
fi
if [[ "${MAX_TEACHER_POSITIVE_RANK}" != "0" ]]; then
  FILTER_ARGS+=(--max-teacher-positive-rank "${MAX_TEACHER_POSITIVE_RANK}")
fi
if [[ "${REQUIRE_TEACHER_MISS_BOUNDARY}" == "1" || "${REQUIRE_TEACHER_MISS_BOUNDARY}" == "true" ]]; then
  FILTER_ARGS+=(--require-teacher-miss-boundary)
fi
if [[ "${MAX_MEMORY_ROWS_PER_FAMILY}" != "0" ]]; then
  FILTER_ARGS+=(--max-memory-rows-per-family "${MAX_MEMORY_ROWS_PER_FAMILY}")
fi

docker run --rm \
  --name "${SESSION}_docker" \
  --gpus "device=0" \
  --shm-size 8g \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVIDIA_VISIBLE_DEVICES=0 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH="${REPO_ROOT}/scripts:${DIFFSAE_DIR}/src" \
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
  -v "${REPO_ROOT}:${REPO_ROOT}" \
  -v "${DIFFSAE_DIR}:${DIFFSAE_DIR}" \
  -w "${REPO_ROOT}" \
  "${IMAGE}" \
  python3 scripts/research_sae_qa_build_recall_memory_root.py \
    --base-root "${BASE_ROOT}" \
    --output-root "${OUTPUT_ROOT}" \
    --teacher-checkpoint "${TEACHER_CHECKPOINT}" \
    --candidate-k 160 \
    --eval-batch-size 64 \
    --indexed-doc-bank \
    --include-teacher-misses \
    "${FILTER_ARGS[@]}" \
    --max-memory-rows "${MAX_MEMORY_ROWS}" \
    --max-pairs-per-row "${MAX_PAIRS_PER_ROW}" \
    --boundary-k 100 \
    --secondary-boundary-k 50 \
    --max-teacher-margin "${MAX_TEACHER_MARGIN}" \
    --memory-row-weight "${MEMORY_ROW_WEIGHT}" \
    --score-family "${SCORE_FAMILY}" \
    --device cuda \
    --matmul-precision high \
    --seed 42625 \
    --note "${NOTE}"

echo "==== QA M5d dynamic-hardneg mine done $(date -Is) ===="
SCRIPT
} >"${HOST_SCRIPT}"

chmod +x "${HOST_SCRIPT}"
tmux new-session -d -s "${SESSION}" \
  "bash '${HOST_SCRIPT}' 2>&1 | tee '${LOG_PATH}'"

echo "started tmux=${SESSION}"
echo "log=${LOG_PATH}"
echo "output_root=${OUTPUT_ROOT}"
REMOTE
