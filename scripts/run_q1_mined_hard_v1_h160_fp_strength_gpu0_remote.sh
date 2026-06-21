#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_mined_hard_v1_h160_fp_strength_gpu0.log}"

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
ABLATION_ROOT="${ABLATION_ROOT:-${RUN_ROOT}/embedded_candidate_roots_h160_fp_strength_ablation}"

TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
RUN_BENCH="${RUN_BENCH:-0}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"
WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING:-1}"

mkdir -p "${LOG_DIR}" "${ABLATION_ROOT}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 mined-hard H160 FP strength ablation start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "log_path=${LOG_PATH}"
echo "builder=${BUILDER}"
echo "train_wrapper=${TRAIN_WRAPPER}"
echo "train_steps=${TRAIN_STEPS} train_eval_every=${TRAIN_EVAL_EVERY}"
echo "weighted_row_sampling=${WEIGHTED_ROW_SAMPLING}"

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

build_variant_root() {
  local variant="$1"
  shift
  local build_args=("$@")
  local train_output="${ABLATION_ROOT}/q1_train_pplx_candidate_root_h160_${variant}"
  local gate_output="${ABLATION_ROOT}/q1_gate_dev_pplx_candidate_root_h160_${variant}"

  echo "==== build variant ${variant} start $(date -Is) ===="
  echo "train_output=${train_output}"
  echo "gate_output=${gate_output}"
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
    min_len = None
    max_len = None
    bad_len = 0
    no_positive = 0
    missing_doc_rows = 0
    weights = []
    for row in iter_jsonl(root / "candidate_rows.jsonl"):
        rows += 1
        ids = [str(v) for v in (row.get("candidate_doc_ids") or row.get("doc_ids") or [])]
        labels = row.get("labels") or []
        bm25 = row.get("bm25_scores") or []
        dense = row.get("dense_scores") or []
        n = len(ids)
        min_len = n if min_len is None else min(min_len, n)
        max_len = n if max_len is None else max(max_len, n)
        if str(row.get("row_category") or "").startswith("mined_hard:"):
            weights.append(float(row.get("row_weight", 0.0)))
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
        "category_filters": manifest.get("category_filters"),
        "heldout_query_overlap": manifest.get("heldout_query_overlap"),
        "old_rankings_present": manifest.get("old_rankings_present"),
        "min_candidate_len": min_len,
        "max_candidate_len": max_len,
        "bad_candidate_len_rows": bad_len,
        "no_positive_rows": no_positive,
        "missing_doc_rows": missing_doc_rows,
        "overlay_weight_min": min(weights) if weights else None,
        "overlay_weight_max": max(weights) if weights else None,
        "overlay_weight_mean": (sum(weights) / len(weights)) if weights else None,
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

  echo "==== build variant ${variant} done $(date -Is) ===="
}

train_variant() {
  local variant="$1"
  local train_root="${ABLATION_ROOT}/q1_train_pplx_candidate_root_h160_${variant}"
  local gate_root="${ABLATION_ROOT}/q1_gate_dev_pplx_candidate_root_h160_${variant}"
  local run_prefix="ii42-rlt-sae-q1data-h160-mined-fp-strength-${variant}-old_init"
  local run_suffix="wrs-${TRAIN_STEPS}step-v1"
  local variant_log="${LOG_DIR}/q1_mined_hard_v1_h160_fp_strength_${variant}_gpu0.log"

  echo "==== train variant ${variant} start $(date -Is) ===="
  echo "train_root=${train_root}"
  echo "gate_root=${gate_root}"
  echo "run_prefix=${run_prefix}"
  echo "run_suffix=${run_suffix}"
  echo "variant_log=${variant_log}"

  LOG_PATH="${variant_log}" \
  MINED_ROOT="${train_root}" \
  MINED_GATE_ROOT="${gate_root}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  RUN_PREFIX="${run_prefix}" \
  RUN_SUFFIX="${run_suffix}" \
  STAGE_B_ROWS_LABEL="q1-data-mined-hard-v1:pplx:candidate160-fp-strength-${variant}-wrs" \
  LINEAGE_SUFFIX="clean CE + mined hard v1 H160 FP strength ${variant}" \
  RUN_BENCH="${RUN_BENCH}" \
  RUN_TRAIN=1 \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  TRAIN_STEPS="${TRAIN_STEPS}" \
  TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
  bash "${TRAIN_WRAPPER}"

  echo "==== train variant ${variant} done $(date -Is) ===="
}

summarize_variant() {
  local variant="$1"
  local summary="${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-mined-fp-strength-${variant}-old_init-b${TRAIN_STEPS}-wrs-${TRAIN_STEPS}step-v1/bm25sae_stageb_summary.json"
  python3 - "${summary}" "${variant}" <<'PY'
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
}

run_variant() {
  local variant="$1"
  shift
  build_variant_root "${variant}" "$@"
  train_variant "${variant}"
  summarize_variant "${variant}"
}

run_variant fp_scale_0p5 --row-weight-scale 0.5
run_variant fp_cap_1p0 --max-row-weight 1.0
run_variant fp_cap_0p8 --max-row-weight 0.8

echo "==== Q1 mined-hard H160 FP strength ablation done $(date -Is) ===="
