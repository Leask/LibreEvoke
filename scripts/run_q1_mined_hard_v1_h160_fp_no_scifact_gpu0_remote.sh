#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_mined_hard_v1_h160_fp_no_scifact_gpu0.log}"

RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1}"
H160_CLEAN_ROOT="${H160_CLEAN_ROOT:-${RUN_ROOT}/embedded_candidate_roots_h160_clean}"
OFFICIAL_ROOT="${OFFICIAL_ROOT:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
D1_RANKINGS_ROOT="${D1_RANKINGS_ROOT:-${RUN_ROOT}/replay_rankings/d1_b9000_top200_fullcorpus}"
OLD_RANKINGS_ROOT="${OLD_RANKINGS_ROOT:-${RUN_ROOT}/replay_rankings/old_m329_top200_fullcorpus}"

TRAIN_BASE_ROOT="${TRAIN_BASE_ROOT:-${H160_CLEAN_ROOT}/q1_train_pplx_candidate_root_h160_clean}"
GATE_BASE_ROOT="${GATE_BASE_ROOT:-${H160_CLEAN_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"
HELDOUT_ROOT="${HELDOUT_ROOT:-${H160_CLEAN_ROOT}/q1_heldout_pplx_candidate_root_h160_clean}"
EVAL_ROOT="${EVAL_ROOT:-${GATE_BASE_ROOT}}"

BUILDER="${BUILDER:-${SCRIPT_ROOT}/scripts/build_q1_mined_hard_v1.py}"
TRAIN_WRAPPER="${TRAIN_WRAPPER:-${SCRIPT_ROOT}/run_q1_mined_hard_v1_h160_mined_gpu0.sh}"
ABLATION_ROOT="${ABLATION_ROOT:-${RUN_ROOT}/embedded_candidate_roots_h160_category_ablation}"
VARIANT="${VARIANT:-fp_no_scifact}"

TRAIN_OUTPUT_ROOT="${TRAIN_OUTPUT_ROOT:-${ABLATION_ROOT}/q1_train_pplx_candidate_root_h160_${VARIANT}}"
GATE_OUTPUT_ROOT="${GATE_OUTPUT_ROOT:-${ABLATION_ROOT}/q1_gate_dev_pplx_candidate_root_h160_${VARIANT}}"

TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
RUN_BENCH="${RUN_BENCH:-0}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"
WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING:-1}"

mkdir -p "${LOG_DIR}" "${ABLATION_ROOT}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 mined-hard H160 ${VARIANT} start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "train_output_root=${TRAIN_OUTPUT_ROOT}"
echo "gate_output_root=${GATE_OUTPUT_ROOT}"
echo "log_path=${LOG_PATH}"

for path in \
  "${TRAIN_BASE_ROOT}/candidate_rows.jsonl" \
  "${TRAIN_BASE_ROOT}/documents.jsonl" \
  "${TRAIN_BASE_ROOT}/queries.jsonl" \
  "${GATE_BASE_ROOT}/candidate_rows.jsonl" \
  "${GATE_BASE_ROOT}/documents.jsonl" \
  "${GATE_BASE_ROOT}/queries.jsonl" \
  "${HELDOUT_ROOT}/queries.jsonl" \
  "${BUILDER}" \
  "${TRAIN_WRAPPER}"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

python3 "${BUILDER}" build-mined-root \
  --base-root "${TRAIN_BASE_ROOT}" \
  --output-root "${TRAIN_OUTPUT_ROOT}" \
  --rankings-root "${D1_RANKINGS_ROOT}" \
  --rankings-split train \
  --old-rankings-root "${OLD_RANKINGS_ROOT}" \
  --heldout-root "${HELDOUT_ROOT}" \
  --extra-document-root-base "${OFFICIAL_ROOT}" \
  --leakage-role train \
  --output-split train \
  --datasets fiqa nfcorpus \
  --include-categories high_score_false_positive \
  --candidate-k 160 \
  --source-top-k 200 \
  --copy-base-files

python3 "${BUILDER}" build-mined-root \
  --base-root "${GATE_BASE_ROOT}" \
  --output-root "${GATE_OUTPUT_ROOT}" \
  --rankings-root "${D1_RANKINGS_ROOT}" \
  --rankings-split gate_dev \
  --old-rankings-root "${OLD_RANKINGS_ROOT}" \
  --heldout-root "${HELDOUT_ROOT}" \
  --extra-document-root-base "${OFFICIAL_ROOT}" \
  --leakage-role gate_dev \
  --output-split validation \
  --datasets fiqa nfcorpus \
  --include-categories high_score_false_positive \
  --candidate-k 160 \
  --source-top-k 200 \
  --copy-base-files

python3 - "${TRAIN_OUTPUT_ROOT}" "${GATE_OUTPUT_ROOT}" <<'PY'
import json
import pathlib
import sys


def iter_jsonl(path: pathlib.Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def audit_root(root_s: str) -> dict:
    root = pathlib.Path(root_s)
    manifest = json.loads((root / "q1_mined_hard_v1_manifest.json").read_text())
    doc_ids = {str(row["id"]) for row in iter_jsonl(root / "documents.jsonl")}
    rows = 0
    min_len = None
    max_len = None
    bad_len = 0
    no_positive = 0
    missing_doc_rows = 0
    for row in iter_jsonl(root / "candidate_rows.jsonl"):
        rows += 1
        ids = [str(v) for v in (row.get("candidate_doc_ids") or row.get("doc_ids") or [])]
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
        if any(doc_id not in doc_ids for doc_id in ids):
            missing_doc_rows += 1
    return {
        "root": str(root),
        "candidate_rows": rows,
        "base_rows": manifest.get("base_rows"),
        "overlay_rows": manifest.get("overlay_rows"),
        "row_categories": manifest.get("row_categories"),
        "datasets": manifest.get("datasets"),
        "category_filters": manifest.get("category_filters"),
        "heldout_query_overlap": manifest.get("heldout_query_overlap"),
        "old_rankings_present": manifest.get("old_rankings_present"),
        "min_candidate_len": min_len,
        "max_candidate_len": max_len,
        "bad_candidate_len_rows": bad_len,
        "no_positive_rows": no_positive,
        "missing_doc_rows": missing_doc_rows,
    }


payload = {"train": audit_root(sys.argv[1]), "gate_dev": audit_root(sys.argv[2])}
print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
for split, stats in payload.items():
    if int(stats["overlay_rows"] or 0) <= 0:
        raise SystemExit(f"{split}: no overlay rows")
    if stats["heldout_query_overlap"] != 0:
        raise SystemExit(f"{split}: heldout query overlap")
    if stats["bad_candidate_len_rows"] or stats["min_candidate_len"] != 160 or stats["max_candidate_len"] != 160:
        raise SystemExit(f"{split}: bad candidate lengths")
    if stats["no_positive_rows"]:
        raise SystemExit(f"{split}: rows without positives")
    if stats["missing_doc_rows"]:
        raise SystemExit(f"{split}: candidate docs missing from documents.jsonl")
PY

VARIANT_LOG="${LOG_DIR}/q1_mined_hard_v1_h160_ablate_${VARIANT}_gpu0.log"
LOG_PATH="${VARIANT_LOG}" \
MINED_ROOT="${TRAIN_OUTPUT_ROOT}" \
MINED_GATE_ROOT="${GATE_OUTPUT_ROOT}" \
EVAL_ROOT="${EVAL_ROOT}" \
RUN_PREFIX="ii42-rlt-sae-q1data-h160-mined-ablate-${VARIANT}-old_init" \
RUN_SUFFIX="wrs-${TRAIN_STEPS}step-v1" \
STAGE_B_ROWS_LABEL="q1-data-mined-hard-v1:pplx:candidate160-ablate-${VARIANT}-wrs" \
LINEAGE_SUFFIX="clean CE + mined hard v1 H160 ablation ${VARIANT}" \
RUN_BENCH="${RUN_BENCH}" \
RUN_TRAIN=1 \
INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING}" \
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
TRAIN_STEPS="${TRAIN_STEPS}" \
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
bash "${TRAIN_WRAPPER}"

SUMMARY="${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-mined-ablate-${VARIANT}-old_init-b${TRAIN_STEPS}-wrs-${TRAIN_STEPS}step-v1/bm25sae_stageb_summary.json"
python3 - "${SUMMARY}" "${VARIANT}" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
variant = sys.argv[2]
payload = json.loads(path.read_text(encoding="utf-8"))
best = payload.get("best_event") or {}
bm = (((best.get("eval") or {}).get("all") or {}).get("bm25_sae_model") or {})
sae = (((best.get("eval") or {}).get("all") or {}).get("sae_model") or {})
print(json.dumps({
    "variant": variant,
    "summary": str(path),
    "best_step": best.get("step"),
    "selection_metric": best.get("selection_metric"),
    "bm25_sae_mrr20": bm.get("mrr@20"),
    "bm25_sae_hit20": bm.get("hit@20"),
    "sae_mrr20": sae.get("mrr@20"),
    "sae_hit20": sae.get("hit@20"),
    "loss": best.get("loss"),
    "elapsed_seconds": payload.get("elapsed_seconds"),
}, ensure_ascii=True, indent=2, sort_keys=True))
PY

echo "==== Q1 mined-hard H160 ${VARIANT} done $(date -Is) ===="
