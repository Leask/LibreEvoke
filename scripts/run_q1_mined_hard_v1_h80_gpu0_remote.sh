#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
MINED_ROOT="${MINED_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots/q1_train_pplx_candidate_root_mined_h80}"
Q1_ROOT="${Q1_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-v1/embedded_candidate_roots}"
EVAL_ROOT="${EVAL_ROOT:-${Q1_ROOT}/q1_gate_dev_pplx_candidate_root}"

RUN_PREFIX="${RUN_PREFIX:-ii42-rlt-sae-q1data-mined-h1-old_init}"
RUN_SUFFIX="${RUN_SUFFIX:-mined-h80-v1}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q1-data-mined-hard-v1:pplx:candidate80}"
LINEAGE_SUFFIX="${LINEAGE_SUFFIX:-clean CE + mined hard v1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
TRAIN_STEPS="${TRAIN_STEPS:-2000}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-500}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000}"
BENCH_BATCHES="${BENCH_BATCHES:-16 24 32}"
BENCH_STEPS="${BENCH_STEPS:-30}"
BENCH_MAX_TRAIN_ROWS="${BENCH_MAX_TRAIN_ROWS:-4096}"
BENCH_MAX_EVAL_ROWS="${BENCH_MAX_EVAL_ROWS:-512}"

mkdir -p "${LOG_DIR}"

if [[ ! -s "${MINED_ROOT}/candidate_rows.jsonl" ]]; then
  echo "missing mined root: ${MINED_ROOT}" >&2
  exit 1
fi
if [[ ! -s "${MINED_ROOT}/q1_mined_hard_v1_manifest.json" ]]; then
  echo "missing mined manifest: ${MINED_ROOT}/q1_mined_hard_v1_manifest.json" >&2
  exit 1
fi

python3 - "${MINED_ROOT}/q1_mined_hard_v1_manifest.json" <<'PY'
import json
import pathlib
import sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text())
overlay = int(payload.get("overlay_rows") or 0)
if overlay <= 0:
    raise SystemExit("mined root has no overlay rows")
print(json.dumps({
    "base_rows": payload.get("base_rows"),
    "overlay_rows": overlay,
    "total_candidate_rows": payload.get("total_candidate_rows"),
    "heldout_query_overlap": payload.get("heldout_query_overlap"),
    "row_categories": payload.get("row_categories"),
}, sort_keys=True))
PY

cd "${SCRIPT_ROOT}"

echo "==== mined H80 bench start $(date -Is) ===="
MODE=bench \
TRAIN_ROOT="${MINED_ROOT}" \
EVAL_ROOT="${EVAL_ROOT}" \
INIT_LABEL=old_init \
RUN_PREFIX="${RUN_PREFIX}" \
RUN_SUFFIX="${RUN_SUFFIX}" \
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL}" \
LINEAGE_SUFFIX="${LINEAGE_SUFFIX}" \
CANDIDATE_K=80 \
BENCH_BATCHES="${BENCH_BATCHES}" \
BENCH_STEPS="${BENCH_STEPS}" \
BENCH_MAX_TRAIN_ROWS="${BENCH_MAX_TRAIN_ROWS}" \
BENCH_MAX_EVAL_ROWS="${BENCH_MAX_EVAL_ROWS}" \
./q1_stageb_d1_gpu0.sh
echo "==== mined H80 bench done $(date -Is) ===="

echo "==== mined H80 train start $(date -Is) ===="
MODE=train \
TRAIN_ROOT="${MINED_ROOT}" \
EVAL_ROOT="${EVAL_ROOT}" \
INIT_LABEL=old_init \
RUN_PREFIX="${RUN_PREFIX}" \
RUN_SUFFIX="${RUN_SUFFIX}" \
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL}" \
LINEAGE_SUFFIX="${LINEAGE_SUFFIX}" \
CANDIDATE_K=80 \
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
TRAIN_STEPS="${TRAIN_STEPS}" \
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
./q1_stageb_d1_gpu0.sh
echo "==== mined H80 train done $(date -Is) ===="
