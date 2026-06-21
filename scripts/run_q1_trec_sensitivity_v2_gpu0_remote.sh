#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_trec_sensitivity_v2_gpu0.log}"

SOURCE_ROOT="${SOURCE_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1/roots}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-trec-sensitivity-v2}"
Q1_H160_ROOT="${Q1_H160_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean}"
Q1_EVAL_ROOT="${Q1_EVAL_ROOT:-${Q1_H160_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"
STAGEB_WRAPPER="${STAGEB_WRAPPER:-${SCRIPT_ROOT}/q1_stageb_d1_gpu0.sh}"
H160_CLEAN_CHECKPOINT="${H160_CLEAN_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-old_init-b2000-clean-ce-v1/bm25sae_stageb_best.pt}"

CANDIDATE_K="${CANDIDATE_K:-160}"
TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"
WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING:-0}"
ROW_WEIGHT_OVERRIDE="${ROW_WEIGHT_OVERRIDE:-1.0}"

mkdir -p "${LOG_DIR}" "${RUN_ROOT}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 TREC sensitivity v2 start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "log_path=${LOG_PATH}"
echo "run_root=${RUN_ROOT}"
echo "source_root=${SOURCE_ROOT}"
echo "q1_eval_root=${Q1_EVAL_ROOT}"
echo "h160_clean_checkpoint=${H160_CLEAN_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} train_steps=${TRAIN_STEPS} row_weight_override=${ROW_WEIGHT_OVERRIDE}"

if [[ "${CANDIDATE_K}" != "160" ]]; then
  echo "this wrapper expects candidate_k=160; got ${CANDIDATE_K}" >&2
  exit 2
fi

for path in \
  "${SOURCE_ROOT}/trec_g0_ce/standalone/train/candidate_rows.jsonl" \
  "${SOURCE_ROOT}/trec_g0_ce/standalone/train/documents.jsonl" \
  "${SOURCE_ROOT}/trec_g0_ce/standalone/train/queries.jsonl" \
  "${SOURCE_ROOT}/trec_g0_ce/standalone/eval/candidate_rows.jsonl" \
  "${SOURCE_ROOT}/trec_g01_ce/standalone/train/candidate_rows.jsonl" \
  "${SOURCE_ROOT}/trec_g01_ce/standalone/train/documents.jsonl" \
  "${SOURCE_ROOT}/trec_g01_ce/standalone/train/queries.jsonl" \
  "${SOURCE_ROOT}/trec_g01_ce/standalone/eval/candidate_rows.jsonl" \
  "${Q1_EVAL_ROOT}/candidate_rows.jsonl" \
  "${Q1_EVAL_ROOT}/documents.jsonl" \
  "${Q1_EVAL_ROOT}/queries.jsonl" \
  "${STAGEB_WRAPPER}" \
  "${H160_CLEAN_CHECKPOINT}"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

echo "---- host GPU state before run ----"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

materialize_weighted_root() {
  local src="$1"
  local dst="$2"
  local weight="$3"
  echo "==== materialize weighted root ${dst} from ${src} row_weight=${weight} ===="
  python3 - "${src}" "${dst}" "${weight}" <<'PY'
import json
import pathlib
import shutil
import sys

src = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2])
weight = float(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)

for name in ("documents.jsonl", "queries.jsonl", "quality_qrels.json"):
    shutil.copy2(src / name, dst / name)

rows = 0
with (src / "candidate_rows.jsonl").open(encoding="utf-8") as inp, (
    dst / "candidate_rows.jsonl"
).open("w", encoding="utf-8") as out:
    for line in inp:
        if not line.strip():
            continue
        row = json.loads(line)
        row["row_weight"] = weight
        out.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")
        rows += 1

manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
manifest["source_root"] = str(src)
manifest["row_weight_override"] = weight
manifest["root_kind"] = f"{manifest.get('root_kind', 'candidate_root')}_row_weight_override"
audit = manifest.setdefault("audit", {})
audit["row_weight_min"] = weight
audit["row_weight_max"] = weight
audit["row_weight_mean"] = weight
manifest["output_root"] = str(dst)
(dst / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(json.dumps({"output": str(dst), "rows": rows, "row_weight": weight}, sort_keys=True))
PY
}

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
families = {
    key: value
    for key, value in groups.items()
    if "trec_dl_explicit_negative" in str(key)
}
train_all = ((best.get("train") or {}).get("all") or {})
train_bm = train_all.get("bm25_sae_model") or {}
train_sae = train_all.get("sae_model") or {}
print(json.dumps({
    "label": label,
    "summary": str(path),
    "best_step": best.get("step"),
    "selection_metric": best.get("selection_metric"),
    "eval_bm25_sae_hit1": all_bm.get("hit@1"),
    "eval_bm25_sae_hit20": all_bm.get("hit@20"),
    "eval_bm25_sae_mrr20": all_bm.get("mrr@20"),
    "eval_sae_hit20": all_sae.get("hit@20"),
    "eval_sae_mrr20": all_sae.get("mrr@20"),
    "train_bm25_sae_hit1": train_bm.get("hit@1"),
    "train_bm25_sae_hit20": train_bm.get("hit@20"),
    "train_bm25_sae_mrr20": train_bm.get("mrr@20"),
    "train_sae_hit20": train_sae.get("hit@20"),
    "train_sae_mrr20": train_sae.get("mrr@20"),
    "loss": best.get("loss"),
    "elapsed_seconds": payload.get("elapsed_seconds"),
    "trec_families": {
        key: (value.get("bm25_sae_model") or {})
        for key, value in families.items()
    },
}, ensure_ascii=True, indent=2, sort_keys=True))
PY
}

run_stageb_train() {
  local variant="$1"
  local root_variant="$2"
  local loss_final_hard_pairwise="$3"
  local train_root="${RUN_ROOT}/roots/${root_variant}_w1/train"
  local output_dir="${RUNS_ROOT}/ii42-rlt-sae-q1data-trec-sens-v2-${variant}-b${TRAIN_STEPS}-v1"
  local variant_log="${LOG_DIR}/q1_trec_sensitivity_v2_${variant}_train_gpu0.log"

  echo "==== train ${variant} start $(date -Is) ===="
  echo "train_root=${train_root}"
  echo "eval_root=${train_root}"
  echo "output_dir=${output_dir}"
  echo "loss_final_hard_pairwise=${loss_final_hard_pairwise}"

  LOG_PATH="${variant_log}" \
  MODE=train \
  TRAIN_ROOT="${train_root}" \
  EVAL_ROOT="${train_root}" \
  INIT_LABEL="h160_clean_trec_sens_v2" \
  INIT_CHECKPOINT="${H160_CLEAN_CHECKPOINT}" \
  RUN_PREFIX="ii42-rlt-sae-q1data-trec-sens-v2-${variant}" \
  RUN_SUFFIX="v1" \
  STAGE_B_ROWS_LABEL="trec-only-2019:${variant}" \
  LINEAGE_SUFFIX="H160 clean checkpoint + TREC-only sensitivity v2 ${variant}" \
  CANDIDATE_K="${CANDIDATE_K}" \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  TRAIN_STEPS="${TRAIN_STEPS}" \
  TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
  LOSS_FINAL_HARD_PAIRWISE="${loss_final_hard_pairwise}" \
  bash "${STAGEB_WRAPPER}"

  summarize_stageb "${variant}:trec2019_train_eval" "${output_dir}/bm25sae_stageb_summary.json"
  echo "==== train ${variant} done $(date -Is) ===="
}

run_eval() {
  local label="$1"
  local checkpoint="$2"
  local train_root="$3"
  local eval_root="$4"
  local run_prefix="$5"
  local rows_label="$6"
  local eval_log="${LOG_DIR}/q1_trec_sensitivity_v2_${run_prefix}_eval_gpu0.log"
  local output_dir="${RUNS_ROOT}/${run_prefix}-b1-v1"

  echo "==== eval ${label} start $(date -Is) ===="
  echo "checkpoint=${checkpoint}"
  echo "train_root=${train_root}"
  echo "eval_root=${eval_root}"
  echo "output_dir=${output_dir}"

  LOG_PATH="${eval_log}" \
  MODE=train \
  TRAIN_ROOT="${train_root}" \
  EVAL_ROOT="${eval_root}" \
  INIT_LABEL="${label}" \
  INIT_CHECKPOINT="${checkpoint}" \
  RUN_PREFIX="${run_prefix}" \
  RUN_SUFFIX="v1" \
  STAGE_B_ROWS_LABEL="${rows_label}" \
  LINEAGE_SUFFIX="TREC sensitivity v2 eval ${label}" \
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
  bash "${STAGEB_WRAPPER}"

  summarize_stageb "${label}" "${output_dir}/bm25sae_stageb_summary.json"
  echo "==== eval ${label} done $(date -Is) ===="
}

train_root_for() {
  local root_variant="$1"
  printf "%s/roots/%s_w1/train" "${RUN_ROOT}" "${root_variant}"
}

eval_root_for() {
  local root_variant="$1"
  printf "%s/roots/%s_w1/eval" "${RUN_ROOT}" "${root_variant}"
}

run_variant_suite() {
  local variant="$1"
  local root_variant="$2"
  local loss_final_hard_pairwise="$3"
  local train_root
  local heldout_root
  local checkpoint
  train_root="$(train_root_for "${root_variant}")"
  heldout_root="$(eval_root_for "${root_variant}")"

  run_stageb_train "${variant}" "${root_variant}" "${loss_final_hard_pairwise}"
  checkpoint="${RUNS_ROOT}/ii42-rlt-sae-q1data-trec-sens-v2-${variant}-b${TRAIN_STEPS}-v1/bm25sae_stageb_best.pt"

  run_eval \
    "${variant}:trec2020_heldout" \
    "${checkpoint}" \
    "${train_root}" \
    "${heldout_root}" \
    "ii42-rlt-sae-q1data-trec-sens-v2-${variant}-heldout-${root_variant}" \
    "trec-only-v2-heldout:${root_variant}"

  run_eval \
    "${variant}:q1_gate" \
    "${checkpoint}" \
    "${train_root}" \
    "${Q1_EVAL_ROOT}" \
    "ii42-rlt-sae-q1data-trec-sens-v2-${variant}-q1gate" \
    "q1-h160-clean-gate:${variant}"
}

materialize_weighted_root "${SOURCE_ROOT}/trec_g0_ce/standalone/train" "${RUN_ROOT}/roots/trec_g0_ce_w1/train" "${ROW_WEIGHT_OVERRIDE}"
materialize_weighted_root "${SOURCE_ROOT}/trec_g0_ce/standalone/eval" "${RUN_ROOT}/roots/trec_g0_ce_w1/eval" 1.0
materialize_weighted_root "${SOURCE_ROOT}/trec_g01_ce/standalone/train" "${RUN_ROOT}/roots/trec_g01_ce_w1/train" "${ROW_WEIGHT_OVERRIDE}"
materialize_weighted_root "${SOURCE_ROOT}/trec_g01_ce/standalone/eval" "${RUN_ROOT}/roots/trec_g01_ce_w1/eval" 1.0

run_eval \
  "h160_clean_baseline:trec2019_g0_train" \
  "${H160_CLEAN_CHECKPOINT}" \
  "$(train_root_for trec_g0_ce)" \
  "$(train_root_for trec_g0_ce)" \
  "ii42-rlt-sae-q1data-trec-sens-v2-h160-baseline-train-trec_g0_ce" \
  "trec-only-v2-train-baseline:trec_g0_ce"

run_eval \
  "h160_clean_baseline:trec2019_g01_train" \
  "${H160_CLEAN_CHECKPOINT}" \
  "$(train_root_for trec_g01_ce)" \
  "$(train_root_for trec_g01_ce)" \
  "ii42-rlt-sae-q1data-trec-sens-v2-h160-baseline-train-trec_g01_ce" \
  "trec-only-v2-train-baseline:trec_g01_ce"

run_variant_suite "trec_only_g0_ce" "trec_g0_ce" "0.0"
run_variant_suite "trec_only_g01_ce" "trec_g01_ce" "0.0"
run_variant_suite "trec_only_g01_pairwise03" "trec_g01_ce" "0.30"

echo "---- host GPU state after run ----"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
echo "==== Q1 TREC sensitivity v2 done $(date -Is) ===="
