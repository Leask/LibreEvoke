#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_mined_hard_v1_h160_clean_gpu0.log}"

H160_ROOT="${H160_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean}"
TRAIN_ROOT="${TRAIN_ROOT:-${H160_ROOT}/q1_train_pplx_candidate_root_h160_clean}"
EVAL_ROOT="${EVAL_ROOT:-${H160_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"

RUN_PREFIX="${RUN_PREFIX:-ii42-rlt-sae-q1data-h160-clean-old_init}"
RUN_SUFFIX="${RUN_SUFFIX:-clean-ce-v1}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q1-data-mined-hard-v1:pplx:candidate160-clean}"
LINEAGE_SUFFIX="${LINEAGE_SUFFIX:-clean CE + H160 clean root}"

CANDIDATE_K="${CANDIDATE_K:-160}"
BENCH_BATCHES="${BENCH_BATCHES:-4 8 12 16}"
BENCH_STEPS="${BENCH_STEPS:-20}"
BENCH_MAX_TRAIN_ROWS="${BENCH_MAX_TRAIN_ROWS:-2048}"
BENCH_MAX_EVAL_ROWS="${BENCH_MAX_EVAL_ROWS:-512}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
TRAIN_STEPS="${TRAIN_STEPS:-2000}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-500}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000}"
RUN_BENCH="${RUN_BENCH:-1}"
RUN_TRAIN="${RUN_TRAIN:-0}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 mined-hard H160 clean Stage-B wrapper start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "run_prefix=${RUN_PREFIX}"
echo "run_suffix=${RUN_SUFFIX}"
echo "candidate_k=${CANDIDATE_K}"
echo "bench_batches=${BENCH_BATCHES}"
echo "train_batch_size=${TRAIN_BATCH_SIZE}"
echo "run_bench=${RUN_BENCH} run_train=${RUN_TRAIN}"
echo "indexed_doc_bank=${INDEXED_DOC_BANK}"
echo "log_path=${LOG_PATH}"

if [[ "${CANDIDATE_K}" != "160" ]]; then
  echo "this wrapper is for candidate_k=160; got ${CANDIDATE_K}" >&2
  exit 2
fi

python3 - "${TRAIN_ROOT}" "${EVAL_ROOT}" <<'PY'
import json
import pathlib
import sys

def audit_root(root_s: str) -> dict:
    root = pathlib.Path(root_s)
    required = ["candidate_rows.jsonl", "documents.jsonl", "queries.jsonl"]
    missing = [name for name in required if not (root / name).is_file() or (root / name).stat().st_size == 0]
    if missing:
        raise SystemExit(f"missing input files under {root}: {missing}")
    rows = 0
    min_len = None
    max_len = None
    short = 0
    no_pos = 0
    with (root / "candidate_rows.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows += 1
            payload = json.loads(line)
            doc_ids = payload.get("candidate_doc_ids") or payload.get("doc_ids") or []
            labels = payload.get("labels") or []
            bm25_scores = payload.get("bm25_scores") or []
            dense_scores = payload.get("dense_scores") or []
            n = len(doc_ids)
            min_len = n if min_len is None else min(min_len, n)
            max_len = n if max_len is None else max(max_len, n)
            if (
                n != 160
                or len(labels) != 160
                or len(bm25_scores) != 160
                or len(dense_scores) != 160
            ):
                short += 1
            if not labels or not any(float(v) > 0 for v in labels):
                no_pos += 1
    return {
        "root": str(root),
        "candidate_rows": rows,
        "min_candidate_len": min_len,
        "max_candidate_len": max_len,
        "bad_candidate_len_rows": short,
        "no_positive_rows": no_pos,
    }

payload = {"train": audit_root(sys.argv[1]), "eval": audit_root(sys.argv[2])}
print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
bad = [
    (split, stats)
    for split, stats in payload.items()
    if stats["bad_candidate_len_rows"] or stats["min_candidate_len"] != 160 or stats["max_candidate_len"] != 160
]
if bad:
    raise SystemExit(f"H160 candidate_rows audit failed: {bad}")
PY

cd "${SCRIPT_ROOT}"

if [[ "${RUN_BENCH}" == "1" ]]; then
  echo "==== H160 clean bench start $(date -Is) ===="
  MODE=bench \
  TRAIN_ROOT="${TRAIN_ROOT}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  INIT_LABEL=old_init \
  RUN_PREFIX="${RUN_PREFIX}" \
  RUN_SUFFIX="${RUN_SUFFIX}" \
  STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL}" \
  LINEAGE_SUFFIX="${LINEAGE_SUFFIX}" \
  CANDIDATE_K=160 \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  BENCH_BATCHES="${BENCH_BATCHES}" \
  BENCH_STEPS="${BENCH_STEPS}" \
  BENCH_MAX_TRAIN_ROWS="${BENCH_MAX_TRAIN_ROWS}" \
  BENCH_MAX_EVAL_ROWS="${BENCH_MAX_EVAL_ROWS}" \
  ./q1_stageb_d1_gpu0.sh
  echo "==== H160 clean bench done $(date -Is) ===="
fi

if [[ "${RUN_TRAIN}" == "1" ]]; then
  echo "==== H160 clean train start $(date -Is) ===="
  MODE=train \
  TRAIN_ROOT="${TRAIN_ROOT}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  INIT_LABEL=old_init \
  RUN_PREFIX="${RUN_PREFIX}" \
  RUN_SUFFIX="${RUN_SUFFIX}" \
  STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL}" \
  LINEAGE_SUFFIX="${LINEAGE_SUFFIX}" \
  CANDIDATE_K=160 \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  TRAIN_STEPS="${TRAIN_STEPS}" \
  TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
  ./q1_stageb_d1_gpu0.sh
  echo "==== H160 clean train done $(date -Is) ===="
fi

echo "==== Q1 mined-hard H160 clean Stage-B wrapper done $(date -Is) ===="
