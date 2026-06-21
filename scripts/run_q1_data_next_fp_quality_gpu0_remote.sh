#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_data_next_fp_quality_gpu0.log}"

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
STAGEB_WRAPPER="${STAGEB_WRAPPER:-${SCRIPT_ROOT}/q1_stageb_d1_gpu0.sh}"
M311_WRAPPER="${M311_WRAPPER:-${SCRIPT_ROOT}/run_q1_mined_hard_v1_m311_smoke_gpu0.sh}"
QUALITY_ROOT="${QUALITY_ROOT:-${RUN_ROOT}/embedded_candidate_roots_h160_fp_quality_v2}"

TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"
WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING:-1}"
RUN_M311_IF_PASS="${RUN_M311_IF_PASS:-1}"
FORCE_M311="${FORCE_M311:-0}"

BASELINE_SELECTION="${BASELINE_SELECTION:-1.773577}"
BASELINE_MRR20="${BASELINE_MRR20:-0.820363}"
BASELINE_HIT20="${BASELINE_HIT20:-0.953215}"

mkdir -p "${LOG_DIR}" "${QUALITY_ROOT}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1-DATA next FP quality start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "log_path=${LOG_PATH}"
echo "quality_root=${QUALITY_ROOT}"
echo "train_steps=${TRAIN_STEPS} weighted_row_sampling=${WEIGHTED_ROW_SAMPLING}"
echo "baseline_selection=${BASELINE_SELECTION} baseline_mrr20=${BASELINE_MRR20}"

for path in \
  "${TRAIN_BASE_ROOT}/candidate_rows.jsonl" \
  "${TRAIN_BASE_ROOT}/documents.jsonl" \
  "${TRAIN_BASE_ROOT}/queries.jsonl" \
  "${GATE_BASE_ROOT}/candidate_rows.jsonl" \
  "${GATE_BASE_ROOT}/documents.jsonl" \
  "${GATE_BASE_ROOT}/queries.jsonl" \
  "${HELDOUT_ROOT}/queries.jsonl" \
  "${BUILDER}" \
  "${STAGEB_WRAPPER}" \
  "${M311_WRAPPER}"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

echo "---- host GPU state before run ----"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

build_variant_root() {
  local variant="$1"
  shift
  local train_output="${QUALITY_ROOT}/q1_train_pplx_candidate_root_h160_${variant}"
  local gate_output="${QUALITY_ROOT}/q1_gate_dev_pplx_candidate_root_h160_${variant}"
  local build_args=("$@")

  echo "==== build FP-quality ${variant} start $(date -Is) ===="
  echo "build_args=${build_args[*]}"

  python3 "${BUILDER}" build-mined-root \
    --base-root "${TRAIN_BASE_ROOT}" \
    --output-root "${train_output}" \
    --rankings-root "${D1_RANKINGS_ROOT}" \
    --rankings-split train \
    --old-rankings-root "${OLD_RANKINGS_ROOT}" \
    --heldout-root "${HELDOUT_ROOT}" \
    --extra-document-root-base "${OFFICIAL_ROOT}" \
    --leakage-role train \
    --output-split train \
    --candidate-k 160 \
    --source-top-k 200 \
    --copy-base-files \
    --include-categories high_score_false_positive \
    --hard-doc-before-positive-only \
    --hard-doc-max-d1-fusion-rank 20 \
    --hard-doc-min-d1-method-count 2 \
    --require-old-reference \
    --max-d1-vs-old-mrr20-delta 0.0 \
    --max-row-weight 0.8 \
    "${build_args[@]}"

  python3 "${BUILDER}" build-mined-root \
    --base-root "${GATE_BASE_ROOT}" \
    --output-root "${gate_output}" \
    --rankings-root "${D1_RANKINGS_ROOT}" \
    --rankings-split gate_dev \
    --old-rankings-root "${OLD_RANKINGS_ROOT}" \
    --heldout-root "${HELDOUT_ROOT}" \
    --extra-document-root-base "${OFFICIAL_ROOT}" \
    --leakage-role gate_dev \
    --output-split validation \
    --candidate-k 160 \
    --source-top-k 200 \
    --copy-base-files \
    --include-categories high_score_false_positive \
    --hard-doc-before-positive-only \
    --hard-doc-max-d1-fusion-rank 20 \
    --hard-doc-min-d1-method-count 2 \
    --require-old-reference \
    --max-d1-vs-old-mrr20-delta 0.0 \
    --max-row-weight 0.8 \
    "${build_args[@]}"

  python3 - "${train_output}" "${gate_output}" <<'PY'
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
    bad_len = 0
    no_positive = 0
    missing_doc_rows = 0
    overlay_weights = []
    for row in iter_jsonl(root / "candidate_rows.jsonl"):
        rows += 1
        ids = [str(v) for v in (row.get("candidate_doc_ids") or [])]
        labels = row.get("labels") or []
        bm25 = row.get("bm25_scores") or []
        dense = row.get("dense_scores") or []
        if len(ids) != 160 or len(labels) != 160 or len(bm25) != 160 or len(dense) != 160:
            bad_len += 1
        if not labels or not any(float(v) > 0 for v in labels):
            no_positive += 1
        if any(doc_id not in doc_ids for doc_id in ids):
            missing_doc_rows += 1
        if str(row.get("row_category") or "").startswith("mined_hard:"):
            overlay_weights.append(float(row.get("row_weight") or 0.0))
    payload = {
        "root": str(root),
        "candidate_rows": rows,
        "base_rows": manifest.get("base_rows"),
        "overlay_rows": manifest.get("overlay_rows"),
        "row_categories": manifest.get("row_categories"),
        "category_filters": manifest.get("category_filters"),
        "heldout_query_overlap": manifest.get("heldout_query_overlap"),
        "old_rankings_present": manifest.get("old_rankings_present"),
        "bad_candidate_len_rows": bad_len,
        "no_positive_rows": no_positive,
        "missing_doc_rows": missing_doc_rows,
        "overlay_weight_min": min(overlay_weights) if overlay_weights else None,
        "overlay_weight_max": max(overlay_weights) if overlay_weights else None,
    }
    if int(payload["overlay_rows"] or 0) <= 0:
        raise SystemExit(f"{root}: no overlay rows")
    if payload["heldout_query_overlap"] != 0:
        raise SystemExit(f"{root}: heldout query overlap")
    if bad_len or no_positive or missing_doc_rows:
        raise SystemExit(json.dumps(payload, sort_keys=True))
    return payload


print(json.dumps({
    "train": audit_root(sys.argv[1]),
    "gate_dev": audit_root(sys.argv[2]),
}, ensure_ascii=True, indent=2, sort_keys=True))
PY

  echo "==== build FP-quality ${variant} done $(date -Is) ===="
}

train_variant() {
  local variant="$1"
  local train_root="${QUALITY_ROOT}/q1_train_pplx_candidate_root_h160_${variant}"
  local run_prefix="ii42-rlt-sae-q1data-h160-mined-fp-quality-${variant}-old_init"
  local run_suffix="wrs-${TRAIN_STEPS}step-v2"
  local variant_log="${LOG_DIR}/q1_data_next_fp_quality_${variant}_gpu0.log"

  echo "==== train FP-quality ${variant} start $(date -Is) ===="
  LOG_PATH="${variant_log}" \
  MODE=train \
  TRAIN_ROOT="${train_root}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  INIT_LABEL=old_init \
  RUN_PREFIX="${run_prefix}" \
  RUN_SUFFIX="${run_suffix}" \
  STAGE_B_ROWS_LABEL="q1-data-mined-hard-v1:h160-fp-quality:${variant}" \
  LINEAGE_SUFFIX="clean CE + H160 FP quality ${variant}" \
  CANDIDATE_K=160 \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  TRAIN_STEPS="${TRAIN_STEPS}" \
  TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
  bash "${STAGEB_WRAPPER}"
  echo "==== train FP-quality ${variant} done $(date -Is) ===="
}

run_variant() {
  local variant="$1"
  shift
  build_variant_root "${variant}" "$@"
  train_variant "${variant}"
}

run_variant fp_quality_oldreg
run_variant fp_quality_scifact_light --dataset-row-weight scifact=0.15
run_variant fp_quality_domain_cap \
  --max-overlay-rows-per-dataset fiqa=384 \
  --max-overlay-rows-per-dataset nfcorpus=192 \
  --max-overlay-rows-per-dataset scifact=32

GATE_SUMMARY="${QUALITY_ROOT}/fp_quality_gate_summary.json"
python3 - \
  "${GATE_SUMMARY}" \
  "${RUNS_ROOT}" \
  "${TRAIN_STEPS}" \
  "${BASELINE_SELECTION}" \
  "${BASELINE_MRR20}" \
  fp_quality_oldreg \
  fp_quality_scifact_light \
  fp_quality_domain_cap <<'PY'
import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
runs_root = pathlib.Path(sys.argv[2])
steps = int(sys.argv[3])
baseline_selection = float(sys.argv[4])
baseline_mrr = float(sys.argv[5])
variants = sys.argv[6:]
rows = []
for variant in variants:
    summary = (
        runs_root
        / f"ii42-rlt-sae-q1data-h160-mined-fp-quality-{variant}-old_init-b{steps}-wrs-{steps}step-v2"
        / "bm25sae_stageb_summary.json"
    )
    payload = json.loads(summary.read_text(encoding="utf-8"))
    best = payload.get("best_event") or {}
    bm = (((best.get("eval") or {}).get("all") or {}).get("bm25_sae_model") or {})
    sae = (((best.get("eval") or {}).get("all") or {}).get("sae_model") or {})
    row = {
        "variant": variant,
        "summary": str(summary),
        "checkpoint": str(summary.parent / "bm25sae_stageb_best.pt"),
        "best_step": best.get("step"),
        "selection_metric": best.get("selection_metric"),
        "bm25_sae_mrr20": bm.get("mrr@20"),
        "bm25_sae_hit20": bm.get("hit@20"),
        "sae_mrr20": sae.get("mrr@20"),
        "sae_hit20": sae.get("hit@20"),
        "loss": best.get("loss"),
    }
    row["passes_h160_gate"] = (
        float(row["selection_metric"] or 0.0) >= baseline_selection
        and float(row["bm25_sae_mrr20"] or 0.0) >= baseline_mrr
    )
    rows.append(row)
passing = [row for row in rows if row["passes_h160_gate"]]
best = max(
    passing,
    key=lambda row: (
        float(row["selection_metric"] or 0.0),
        float(row["bm25_sae_mrr20"] or 0.0),
        float(row["bm25_sae_hit20"] or 0.0),
    ),
    default=None,
)
result = {
    "baseline": {
        "selection_metric": baseline_selection,
        "bm25_sae_mrr20": baseline_mrr,
    },
    "best_pass": best,
    "rows": rows,
}
out.write_text(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
PY

BEST_VARIANT="$(
python3 - "${GATE_SUMMARY}" <<'PY'
import json
import pathlib
import sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
best = payload.get("best_pass") or {}
print(best.get("variant") or "")
PY
)"

if [[ -n "${BEST_VARIANT}" && "${RUN_M311_IF_PASS}" == "1" ]]; then
  BEST_CHECKPOINT="$(
  python3 - "${GATE_SUMMARY}" <<'PY'
import json
import pathlib
import sys
payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
best = payload.get("best_pass") or {}
print(best.get("checkpoint") or "")
PY
  )"
  M311_RUN_NAME="ii42-rlt-sae-q1data-h160-fp-quality-${BEST_VARIANT}-b${TRAIN_STEPS}-m311-smoke-v2"
  echo "==== best FP-quality variant passed gate: ${BEST_VARIANT}; running M311 smoke ===="
  CHECKPOINT="${BEST_CHECKPOINT}" \
  RUN_NAME="${M311_RUN_NAME}" \
  LOG_PATH="${LOG_DIR}/q1_data_next_fp_quality_${BEST_VARIANT}_m311_gpu0.log" \
  FORCE="${FORCE_M311}" \
  bash "${M311_WRAPPER}"

  python3 - "${RUNS_ROOT}/${M311_RUN_NAME}" "${QUALITY_ROOT}/fp_quality_m311_summary.json" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
datasets = ["fiqa", "nfcorpus", "scifact"]
metrics = {}
for dataset in datasets:
    path = root / dataset / "eval" / "m311_full_corpus_latent_bm25_eval.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics[dataset] = (payload.get("metrics") or {})["bm25_latent_bm25_score_fusion"]
macro = {}
for key in ("mrr@20", "ndcg@10", "recall@100", "map@100"):
    macro[key] = sum(float(metrics[dataset][key]) for dataset in datasets) / len(datasets)
result = {"root": str(root), "metrics": metrics, "macro": macro}
out.write_text(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
PY
else
  echo "no FP-quality variant passed H160 clean gate; skip M311 smoke"
fi

echo "---- host GPU state after run ----"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
echo "==== Q1-DATA next FP quality done $(date -Is) ===="
