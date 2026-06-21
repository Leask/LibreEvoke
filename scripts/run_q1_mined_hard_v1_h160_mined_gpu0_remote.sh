#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_mined_hard_v1_h160_mined_gpu0.log}"

RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1}"
H160_CLEAN_ROOT="${H160_CLEAN_ROOT:-${RUN_ROOT}/embedded_candidate_roots_h160_clean}"
MINED_ROOT="${MINED_ROOT:-${RUN_ROOT}/embedded_candidate_roots/q1_train_pplx_candidate_root_mined_h160}"
MINED_GATE_ROOT="${MINED_GATE_ROOT:-${RUN_ROOT}/embedded_candidate_roots/q1_gate_dev_pplx_candidate_root_mined_h160}"
EVAL_ROOT="${EVAL_ROOT:-${H160_CLEAN_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"

RUN_PREFIX="${RUN_PREFIX:-ii42-rlt-sae-q1data-h160-mined-old_init}"
RUN_SUFFIX="${RUN_SUFFIX:-mined-h160-v1}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q1-data-mined-hard-v1:pplx:candidate160-mined}"
LINEAGE_SUFFIX="${LINEAGE_SUFFIX:-clean CE + mined hard v1 + H160}"

CANDIDATE_K="${CANDIDATE_K:-160}"
BENCH_BATCHES="${BENCH_BATCHES:-16}"
BENCH_STEPS="${BENCH_STEPS:-20}"
BENCH_MAX_TRAIN_ROWS="${BENCH_MAX_TRAIN_ROWS:-2048}"
BENCH_MAX_EVAL_ROWS="${BENCH_MAX_EVAL_ROWS:-512}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
TRAIN_STEPS="${TRAIN_STEPS:-2000}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-500}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000}"
RUN_BENCH="${RUN_BENCH:-1}"
RUN_TRAIN="${RUN_TRAIN:-1}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"
WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING:-0}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 mined-hard H160 mined Stage-B wrapper start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "mined_root=${MINED_ROOT}"
echo "mined_gate_root=${MINED_GATE_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "run_prefix=${RUN_PREFIX}"
echo "run_suffix=${RUN_SUFFIX}"
echo "candidate_k=${CANDIDATE_K}"
echo "bench_batches=${BENCH_BATCHES}"
echo "train_batch_size=${TRAIN_BATCH_SIZE}"
echo "run_bench=${RUN_BENCH} run_train=${RUN_TRAIN}"
echo "indexed_doc_bank=${INDEXED_DOC_BANK}"
echo "weighted_row_sampling=${WEIGHTED_ROW_SAMPLING}"
echo "log_path=${LOG_PATH}"

if [[ "${CANDIDATE_K}" != "160" ]]; then
  echo "this wrapper is for candidate_k=160; got ${CANDIDATE_K}" >&2
  exit 2
fi

for path in \
  "${MINED_ROOT}/candidate_rows.jsonl" \
  "${MINED_ROOT}/documents.jsonl" \
  "${MINED_ROOT}/queries.jsonl" \
  "${MINED_ROOT}/q1_mined_hard_v1_manifest.json" \
  "${MINED_GATE_ROOT}/candidate_rows.jsonl" \
  "${MINED_GATE_ROOT}/q1_mined_hard_v1_manifest.json" \
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${EVAL_ROOT}/documents.jsonl" \
  "${EVAL_ROOT}/queries.jsonl"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

python3 - "${MINED_ROOT}" "${EVAL_ROOT}" "${MINED_GATE_ROOT}" <<'PY'
import json
import pathlib
import sys


def iter_jsonl(path: pathlib.Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def audit_candidate_root(root_s: str, require_overlay: bool) -> dict:
    root = pathlib.Path(root_s)
    manifest_path = root / "q1_mined_hard_v1_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    rows = 0
    min_len = None
    max_len = None
    bad_len = 0
    no_positive = 0
    for row in iter_jsonl(root / "candidate_rows.jsonl"):
        rows += 1
        ids = row.get("candidate_doc_ids") or row.get("doc_ids") or []
        labels = row.get("labels") or []
        bm25 = row.get("bm25_scores") or []
        dense = row.get("dense_scores") or []
        n = len(ids)
        min_len = n if min_len is None else min(min_len, n)
        max_len = n if max_len is None else max(max_len, n)
        if n != 160 or len(labels) != 160 or len(bm25) != 160 or len(dense) != 160:
            bad_len += 1
        if not labels or not any(float(v) > 0 for v in labels):
            no_positive += 1
    payload = {
        "root": str(root),
        "candidate_rows": rows,
        "min_candidate_len": min_len,
        "max_candidate_len": max_len,
        "bad_candidate_len_rows": bad_len,
        "no_positive_rows": no_positive,
        "base_rows": manifest.get("base_rows"),
        "overlay_rows": manifest.get("overlay_rows"),
        "row_categories": manifest.get("row_categories"),
        "heldout_query_overlap": manifest.get("heldout_query_overlap"),
        "old_rankings_present": manifest.get("old_rankings_present"),
    }
    if require_overlay and int(payload["overlay_rows"] or 0) <= 0:
        raise SystemExit(f"{root}: no overlay rows")
    if payload["heldout_query_overlap"] not in (None, 0):
        raise SystemExit(f"{root}: heldout query overlap")
    if bad_len or min_len != 160 or max_len != 160:
        raise SystemExit(f"{root}: bad candidate lengths")
    if no_positive:
        raise SystemExit(f"{root}: rows without positives")
    return payload


payload = {
    "train_mined": audit_candidate_root(sys.argv[1], True),
    "eval_clean": audit_candidate_root(sys.argv[2], False),
    "gate_mined": audit_candidate_root(sys.argv[3], True),
}
print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
PY

cd "${SCRIPT_ROOT}"

if [[ "${RUN_BENCH}" == "1" ]]; then
  echo "==== H160 mined bench start $(date -Is) ===="
  MODE=bench \
  TRAIN_ROOT="${MINED_ROOT}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  INIT_LABEL=old_init \
  RUN_PREFIX="${RUN_PREFIX}" \
  RUN_SUFFIX="${RUN_SUFFIX}" \
  STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL}" \
  LINEAGE_SUFFIX="${LINEAGE_SUFFIX}" \
  CANDIDATE_K=160 \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING}" \
  BENCH_BATCHES="${BENCH_BATCHES}" \
  BENCH_STEPS="${BENCH_STEPS}" \
  BENCH_MAX_TRAIN_ROWS="${BENCH_MAX_TRAIN_ROWS}" \
  BENCH_MAX_EVAL_ROWS="${BENCH_MAX_EVAL_ROWS}" \
  ./q1_stageb_d1_gpu0.sh
  echo "==== H160 mined bench done $(date -Is) ===="
fi

if [[ "${RUN_TRAIN}" == "1" ]]; then
  echo "==== H160 mined train start $(date -Is) ===="
  MODE=train \
  TRAIN_ROOT="${MINED_ROOT}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  INIT_LABEL=old_init \
  RUN_PREFIX="${RUN_PREFIX}" \
  RUN_SUFFIX="${RUN_SUFFIX}" \
  STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL}" \
  LINEAGE_SUFFIX="${LINEAGE_SUFFIX}" \
  CANDIDATE_K=160 \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  TRAIN_STEPS="${TRAIN_STEPS}" \
  TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
  ./q1_stageb_d1_gpu0.sh
  echo "==== H160 mined train done $(date -Is) ===="
fi

echo "==== Q1 mined-hard H160 mined Stage-B wrapper done $(date -Is) ===="
