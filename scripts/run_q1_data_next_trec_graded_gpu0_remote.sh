#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_data_next_trec_graded_gpu0.log}"

RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-trec-graded-v3}"
Q1_H160_ROOT="${Q1_H160_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean}"
Q1_TRAIN_ROOT="${Q1_TRAIN_ROOT:-${Q1_H160_ROOT}/q1_train_pplx_candidate_root_h160_clean}"
Q1_EVAL_ROOT="${Q1_EVAL_ROOT:-${Q1_H160_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"
H160_CLEAN_CHECKPOINT="${H160_CLEAN_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-old_init-b2000-clean-ce-v1/bm25sae_stageb_best.pt}"
TREC_QUERY_ROOT="${TREC_QUERY_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1/trec_dl_query_embeddings_pplx}"

BUILDER="${BUILDER:-${SCRIPT_ROOT}/scripts/build_q1_trec_dl_explicit_negative_roots.py}"
STAGEB_WRAPPER="${STAGEB_WRAPPER:-${SCRIPT_ROOT}/q1_stageb_d1_gpu0.sh}"

TREC_VARIANT="${TREC_VARIANT:-trec_g01_graded}"
CANDIDATE_K="${CANDIDATE_K:-160}"
TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"
WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING:-0}"
GRADED_PAIRWISE_TOP_NEGATIVES="${GRADED_PAIRWISE_TOP_NEGATIVES:-32}"
GRADED_PAIRWISE_MARGIN="${GRADED_PAIRWISE_MARGIN:-0.05}"

mkdir -p "${LOG_DIR}" "${RUN_ROOT}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1-DATA next TREC graded start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "log_path=${LOG_PATH}"
echo "run_root=${RUN_ROOT}"
echo "q1_eval_root=${Q1_EVAL_ROOT}"
echo "h160_clean_checkpoint=${H160_CLEAN_CHECKPOINT}"
echo "trec_query_root=${TREC_QUERY_ROOT}"
echo "train_steps=${TRAIN_STEPS} graded_margin=${GRADED_PAIRWISE_MARGIN}"

for path in \
  "${BUILDER}" \
  "${STAGEB_WRAPPER}" \
  "${Q1_TRAIN_ROOT}/candidate_rows.jsonl" \
  "${Q1_EVAL_ROOT}/candidate_rows.jsonl" \
  "${H160_CLEAN_CHECKPOINT}" \
  "${TREC_QUERY_ROOT}/queries.jsonl"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

echo "---- host GPU state before run ----"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

echo "==== build TREC graded root start $(date -Is) ===="
python3 "${BUILDER}" \
  --variant "${TREC_VARIANT}" \
  --output-root "${RUN_ROOT}/roots" \
  --query-root "${TREC_QUERY_ROOT}" \
  --q1-train-root "${Q1_TRAIN_ROOT}" \
  --q1-eval-root "${Q1_EVAL_ROOT}" \
  --candidate-k "${CANDIDATE_K}" \
  --positive-min-grade 2 \
  --negative-max-grade 1 \
  --max-positives 16 \
  --row-weight 1.0 \
  --repeat 24
echo "==== build TREC graded root done $(date -Is) ===="

TRAIN_ROOT="${RUN_ROOT}/roots/${TREC_VARIANT}/standalone/train"
HELDOUT_ROOT="${RUN_ROOT}/roots/${TREC_VARIANT}/standalone/eval"

python3 - "${TRAIN_ROOT}" "${HELDOUT_ROOT}" <<'PY'
import json
import pathlib
import sys


def iter_jsonl(path: pathlib.Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def audit(root_s: str) -> dict:
    root = pathlib.Path(root_s)
    rows = 0
    graded = 0
    judged = 0
    rel1 = 0
    for row in iter_jsonl(root / "candidate_rows.jsonl"):
        rows += 1
        grades = row.get("graded_labels") or []
        if len(grades) >= 160:
            graded += 1
            judged += sum(1 for value in grades[:160] if float(value) >= 0)
            rel1 += sum(1 for value in grades[:160] if float(value) == 1.0)
    manifest = json.loads((root / "manifest.json").read_text())
    payload = {
        "root": str(root),
        "rows": rows,
        "rows_with_graded_labels": graded,
        "judged_candidates": judged,
        "rel1_candidates": rel1,
        "audit": manifest.get("audit"),
    }
    if rows <= 0 or graded != rows:
        raise SystemExit(json.dumps(payload, sort_keys=True))
    return payload


print(json.dumps({"train": audit(sys.argv[1]), "heldout": audit(sys.argv[2])}, indent=2, sort_keys=True))
PY

summarize_stageb() {
  local label="$1"
  local summary="$2"
  python3 - "${label}" "${summary}" <<'PY'
import json
import pathlib
import sys

label = sys.argv[1]
path = pathlib.Path(sys.argv[2])
payload = json.loads(path.read_text(encoding="utf-8"))
best = payload.get("best_event") or {}
groups = best.get("eval") or {}
all_bm = (groups.get("all") or {}).get("bm25_sae_model") or {}
all_sae = (groups.get("all") or {}).get("sae_model") or {}
print(json.dumps({
    "label": label,
    "summary": str(path),
    "best_step": best.get("step"),
    "selection_metric": best.get("selection_metric"),
    "bm25_sae_hit1": all_bm.get("hit@1"),
    "bm25_sae_hit20": all_bm.get("hit@20"),
    "bm25_sae_mrr20": all_bm.get("mrr@20"),
    "sae_hit20": all_sae.get("hit@20"),
    "sae_mrr20": all_sae.get("mrr@20"),
    "loss": best.get("loss"),
    "loss_final_graded_pairwise": best.get("loss_final_graded_pairwise"),
    "loss_sae_graded_pairwise": best.get("loss_sae_graded_pairwise"),
    "elapsed_seconds": payload.get("elapsed_seconds"),
}, ensure_ascii=True, indent=2, sort_keys=True))
PY
}

run_eval() {
  local label="$1"
  local checkpoint="$2"
  local train_root="$3"
  local eval_root="$4"
  local run_prefix="$5"
  local rows_label="$6"
  local eval_log="${LOG_DIR}/q1_data_next_trec_graded_${run_prefix}_eval_gpu0.log"
  local output_dir="${RUNS_ROOT}/${run_prefix}-b1-v3"

  echo "==== eval ${label} start $(date -Is) ===="
  LOG_PATH="${eval_log}" \
  MODE=train \
  TRAIN_ROOT="${train_root}" \
  EVAL_ROOT="${eval_root}" \
  INIT_LABEL="${label}" \
  INIT_CHECKPOINT="${checkpoint}" \
  RUN_PREFIX="${run_prefix}" \
  RUN_SUFFIX="v3" \
  STAGE_B_ROWS_LABEL="${rows_label}" \
  LINEAGE_SUFFIX="TREC graded eval ${label}" \
  CANDIDATE_K="${CANDIDATE_K}" \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  WEIGHTED_ROW_SAMPLING=0 \
  TRAIN_BATCH_SIZE=4 \
  TRAIN_STEPS=1 \
  TRAIN_EVAL_EVERY=1 \
  TRAIN_SAVE_STEPS="" \
  LR=0 \
  LOSS_MULTI_CE=0 \
  LOSS_FINAL_HARD_PAIRWISE=0 \
  LOSS_SAE_HARD_PAIRWISE=0 \
  LOSS_FINAL_GRADED_PAIRWISE=0 \
  LOSS_SAE_GRADED_PAIRWISE=0 \
  bash "${STAGEB_WRAPPER}"
  summarize_stageb "${label}" "${output_dir}/bm25sae_stageb_summary.json"
  echo "==== eval ${label} done $(date -Is) ===="
}

run_stageb_train() {
  local variant="$1"
  local loss_multi_ce="$2"
  local loss_final_graded="$3"
  local loss_sae_graded="$4"
  local run_prefix="ii42-rlt-sae-q1data-trec-graded-v3-${variant}"
  local run_suffix="v3"
  local variant_log="${LOG_DIR}/q1_data_next_trec_graded_${variant}_train_gpu0.log"
  local output_dir="${RUNS_ROOT}/${run_prefix}-b${TRAIN_STEPS}-${run_suffix}"

  echo "==== train TREC graded ${variant} start $(date -Is) ===="
  echo "loss_multi_ce=${loss_multi_ce} loss_final_graded=${loss_final_graded} loss_sae_graded=${loss_sae_graded}"
  LOG_PATH="${variant_log}" \
  MODE=train \
  TRAIN_ROOT="${TRAIN_ROOT}" \
  EVAL_ROOT="${TRAIN_ROOT}" \
  INIT_LABEL="h160_clean_trec_graded_v3" \
  INIT_CHECKPOINT="${H160_CLEAN_CHECKPOINT}" \
  RUN_PREFIX="${run_prefix}" \
  RUN_SUFFIX="${run_suffix}" \
  STAGE_B_ROWS_LABEL="trec-graded-2019:${variant}" \
  LINEAGE_SUFFIX="H160 clean checkpoint + TREC query-local graded ${variant}" \
  CANDIDATE_K="${CANDIDATE_K}" \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  TRAIN_STEPS="${TRAIN_STEPS}" \
  TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
  LOSS_MULTI_CE="${loss_multi_ce}" \
  LOSS_FINAL_GRADED_PAIRWISE="${loss_final_graded}" \
  LOSS_SAE_GRADED_PAIRWISE="${loss_sae_graded}" \
  GRADED_PAIRWISE_TOP_NEGATIVES="${GRADED_PAIRWISE_TOP_NEGATIVES}" \
  GRADED_PAIRWISE_MARGIN="${GRADED_PAIRWISE_MARGIN}" \
  GRADED_PAIRWISE_MODE=positive_vs_nonpositive \
  bash "${STAGEB_WRAPPER}"
  summarize_stageb "${variant}:trec2019_train_eval" "${output_dir}/bm25sae_stageb_summary.json"
  echo "==== train TREC graded ${variant} done $(date -Is) ===="
}

run_variant_suite() {
  local variant="$1"
  local loss_multi_ce="$2"
  local loss_final_graded="$3"
  local loss_sae_graded="$4"
  local run_prefix="ii42-rlt-sae-q1data-trec-graded-v3-${variant}"
  local checkpoint="${RUNS_ROOT}/${run_prefix}-b${TRAIN_STEPS}-v3/bm25sae_stageb_best.pt"

  run_stageb_train "${variant}" "${loss_multi_ce}" "${loss_final_graded}" "${loss_sae_graded}"

  run_eval \
    "${variant}:trec2020_heldout" \
    "${checkpoint}" \
    "${TRAIN_ROOT}" \
    "${HELDOUT_ROOT}" \
    "${run_prefix}-heldout" \
    "trec-graded-v3-heldout"

  run_eval \
    "${variant}:q1_gate" \
    "${checkpoint}" \
    "${TRAIN_ROOT}" \
    "${Q1_EVAL_ROOT}" \
    "${run_prefix}-q1gate" \
    "q1-h160-clean-gate:${variant}"
}

run_eval \
  "h160_clean_baseline:trec2019_g01_train" \
  "${H160_CLEAN_CHECKPOINT}" \
  "${TRAIN_ROOT}" \
  "${TRAIN_ROOT}" \
  "ii42-rlt-sae-q1data-trec-graded-v3-h160-baseline-train" \
  "trec-graded-v3-train-baseline"

run_eval \
  "h160_clean_baseline:trec2020_g01_heldout" \
  "${H160_CLEAN_CHECKPOINT}" \
  "${TRAIN_ROOT}" \
  "${HELDOUT_ROOT}" \
  "ii42-rlt-sae-q1data-trec-graded-v3-h160-baseline-heldout" \
  "trec-graded-v3-heldout-baseline"

run_variant_suite trec_g01_gradepair_final 0.0 1.0 0.0
run_variant_suite trec_g01_gradepair_sae 0.0 0.0 1.0
run_variant_suite trec_g01_gradepair_final_ce01 0.1 0.5 0.0

SUMMARY_JSON="${RUN_ROOT}/trec_graded_v3_summary.json"
python3 - "${SUMMARY_JSON}" "${RUNS_ROOT}" "${TRAIN_STEPS}" <<'PY'
import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
runs_root = pathlib.Path(sys.argv[2])
steps = int(sys.argv[3])
variants = [
    "trec_g01_gradepair_final",
    "trec_g01_gradepair_sae",
    "trec_g01_gradepair_final_ce01",
]


def read_summary(path: pathlib.Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    best = payload.get("best_event") or {}
    bm = ((((best.get("eval") or {}).get("all") or {}).get("bm25_sae_model")) or {})
    sae = ((((best.get("eval") or {}).get("all") or {}).get("sae_model")) or {})
    return {
        "summary": str(path),
        "best_step": best.get("step"),
        "selection_metric": best.get("selection_metric"),
        "bm25_sae_hit1": bm.get("hit@1"),
        "bm25_sae_hit20": bm.get("hit@20"),
        "bm25_sae_mrr20": bm.get("mrr@20"),
        "sae_hit20": sae.get("hit@20"),
        "sae_mrr20": sae.get("mrr@20"),
        "loss": best.get("loss"),
        "loss_final_graded_pairwise": best.get("loss_final_graded_pairwise"),
        "loss_sae_graded_pairwise": best.get("loss_sae_graded_pairwise"),
    }


result = {
    "baseline": {
        "train": read_summary(
            runs_root / "ii42-rlt-sae-q1data-trec-graded-v3-h160-baseline-train-b1-v3" / "bm25sae_stageb_summary.json"
        ),
        "heldout": read_summary(
            runs_root / "ii42-rlt-sae-q1data-trec-graded-v3-h160-baseline-heldout-b1-v3" / "bm25sae_stageb_summary.json"
        ),
    },
    "variants": {},
}
for variant in variants:
    prefix = f"ii42-rlt-sae-q1data-trec-graded-v3-{variant}"
    result["variants"][variant] = {
        "train": read_summary(
            runs_root / f"{prefix}-b{steps}-v3" / "bm25sae_stageb_summary.json"
        ),
        "heldout": read_summary(
            runs_root / f"{prefix}-heldout-b1-v3" / "bm25sae_stageb_summary.json"
        ),
        "q1_gate": read_summary(
            runs_root / f"{prefix}-q1gate-b1-v3" / "bm25sae_stageb_summary.json"
        ),
    }
out.write_text(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
PY

echo "---- host GPU state after run ----"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
echo "==== Q1-DATA next TREC graded done $(date -Is) ===="
