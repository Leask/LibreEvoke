#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_h160_objective_noharm_v1_gpu0.log}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-objective-noharm-v1}"

H160_ROOT="${H160_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean}"
TRAIN_ROOT="${TRAIN_ROOT:-${H160_ROOT}/q1_train_pplx_candidate_root_h160_clean}"
EVAL_ROOT="${EVAL_ROOT:-${H160_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt}"
STAGEB_WRAPPER="${STAGEB_WRAPPER:-${SCRIPT_ROOT}/q1_stageb_d1_gpu0.sh}"
M311_WRAPPER="${M311_WRAPPER:-${SCRIPT_ROOT}/run_q1_h160_fusion_weight_m311_gpu0.sh}"

CANDIDATE_K="${CANDIDATE_K:-160}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
LR="${LR:-2.0e-6}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"
BM25_WEIGHTS="${BM25_WEIGHTS:-0.45 0.46}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"

mkdir -p "${LOG_DIR}" "${RUN_ROOT}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 H160 objective noharm v1 start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "run_root=${RUN_ROOT}"
echo "log_path=${LOG_PATH}"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "train_steps=${TRAIN_STEPS} batch=${TRAIN_BATCH_SIZE} lr=${LR}"
echo "bm25_weights=${BM25_WEIGHTS} datasets=${DATASETS}"

for path in \
  "${TRAIN_ROOT}/candidate_rows.jsonl" \
  "${TRAIN_ROOT}/documents.jsonl" \
  "${TRAIN_ROOT}/queries.jsonl" \
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${EVAL_ROOT}/documents.jsonl" \
  "${EVAL_ROOT}/queries.jsonl" \
  "${INIT_CHECKPOINT}" \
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

variant_loss_multi_ce() {
  case "$1" in
    noharm02) printf '0.8' ;;
    noharm05) printf '0.6' ;;
    *) echo "unknown variant $1" >&2; exit 2 ;;
  esac
}

variant_loss_noharm() {
  case "$1" in
    noharm02) printf '0.2' ;;
    noharm05) printf '0.5' ;;
    *) echo "unknown variant $1" >&2; exit 2 ;;
  esac
}

run_train_variant() {
  local variant="$1"
  local multi_ce
  local noharm
  multi_ce="$(variant_loss_multi_ce "${variant}")"
  noharm="$(variant_loss_noharm "${variant}")"
  local run_prefix="ii42-rlt-sae-q1data-h160-objective-noharm-v1-${variant}"
  local output_dir="${RUNS_ROOT}/${run_prefix}-b${TRAIN_STEPS}-v1"

  if [[ -s "${output_dir}/bm25sae_stageb_best.pt" && "${FORCE_TRAIN:-0}" != "1" ]]; then
    echo "skip completed train ${variant}: ${output_dir}"
    return 0
  fi

  echo "==== train ${variant} start $(date -Is) ===="
  echo "loss_multi_ce=${multi_ce}"
  echo "loss_final_bm25_noharm=${noharm}"
  MODE=train \
  TRAIN_ROOT="${TRAIN_ROOT}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  INIT_LABEL="step7000_objective_noharm_v1" \
  INIT_CHECKPOINT="${INIT_CHECKPOINT}" \
  RUN_PREFIX="${run_prefix}" \
  RUN_SUFFIX="v1" \
  STAGE_B_ROWS_LABEL="q1-data-h160-clean:objective-noharm-v1:${variant}" \
  LINEAGE_SUFFIX="H160 clean root + step7000 + objective noharm v1 ${variant}" \
  CANDIDATE_K="${CANDIDATE_K}" \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  WEIGHTED_ROW_SAMPLING=0 \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  TRAIN_STEPS="${TRAIN_STEPS}" \
  TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
  LR="${LR}" \
  LOSS_MULTI_CE="${multi_ce}" \
  LOSS_FINAL_BM25_NOHARM="${noharm}" \
  LOSS_SAE_BM25_NOHARM=0.0 \
  BM25_NOHARM_MIN_POSITIVE=0.75 \
  BM25_NOHARM_MARGIN=0.05 \
  BM25_NOHARM_TOP_NEGATIVES=16 \
  bash "${STAGEB_WRAPPER}"
  echo "==== train ${variant} done $(date -Is) ===="
}

run_m311_variant() {
  local variant="$1"
  local run_prefix="ii42-rlt-sae-q1data-h160-objective-noharm-v1-${variant}"
  local checkpoint="${RUNS_ROOT}/${run_prefix}-b${TRAIN_STEPS}-v1/bm25sae_stageb_best.pt"
  if [[ ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint after train: ${checkpoint}" >&2
    exit 1
  fi
  echo "==== M311 ${variant} start $(date -Is) ===="
  CHECKPOINT="${checkpoint}" \
  RUN_PREFIX="${run_prefix}" \
  LOG_PATH="${LOG_DIR}/q1_h160_objective_noharm_v1_${variant}_m311_gpu0.log" \
  BM25_WEIGHTS="${BM25_WEIGHTS}" \
  SAE_WEIGHT=1.0 \
  DATASETS="${DATASETS}" \
  bash "${M311_WRAPPER}"
  echo "==== M311 ${variant} done $(date -Is) ===="
}

summarize_results() {
  local summary_json="${RUN_ROOT}/objective_noharm_v1_summary.json"
  local summary_tsv="${RUN_ROOT}/objective_noharm_v1_summary.tsv"
  python3 - "${RUNS_ROOT}" "${RUN_ROOT}" "${TRAIN_STEPS}" "${summary_json}" "${summary_tsv}" <<'PY'
from __future__ import annotations

import json
import pathlib
import sys

runs_root = pathlib.Path(sys.argv[1])
run_root = pathlib.Path(sys.argv[2])
train_steps = sys.argv[3]
summary_json = pathlib.Path(sys.argv[4])
summary_tsv = pathlib.Path(sys.argv[5])
variants = ["noharm02", "noharm05"]
weights = ["0p45", "0p46"]
datasets = ["scifact", "nfcorpus", "fiqa"]

rows = []
for variant in variants:
    train_prefix = f"ii42-rlt-sae-q1data-h160-objective-noharm-v1-{variant}"
    train_summary_path = runs_root / f"{train_prefix}-b{train_steps}-v1" / "bm25sae_stageb_summary.json"
    train_summary = json.loads(train_summary_path.read_text()) if train_summary_path.exists() else {}
    best = train_summary.get("best_event") or {}
    eval_all = (((best.get("eval") or {}).get("all") or {}).get("bm25_sae_model") or {})
    for weight in weights:
        per_dataset = {}
        for dataset in datasets:
            path = (
                runs_root
                / f"{train_prefix}-bm25w{weight}-m311-v1"
                / dataset
                / "eval"
                / "m311_full_corpus_latent_bm25_eval.json"
            )
            payload = json.loads(path.read_text())
            metrics = (payload.get("metrics") or {})["bm25_latent_bm25_score_fusion"]
            per_dataset[dataset] = {
                "mrr@20": metrics.get("mrr@20"),
                "ndcg@10": metrics.get("ndcg@10"),
                "recall@100": metrics.get("recall@100"),
                "map@100": metrics.get("map@100"),
            }
        macro = {
            metric: sum(float(per_dataset[d][metric]) for d in datasets) / len(datasets)
            for metric in ("mrr@20", "ndcg@10", "recall@100", "map@100")
        }
        rows.append({
            "variant": variant,
            "bm25_weight": weight.replace("p", "."),
            "train_best_step": best.get("step"),
            "train_selection": best.get("selection_metric"),
            "train_eval_mrr@20": eval_all.get("mrr@20"),
            "train_eval_hit@20": eval_all.get("hit@20"),
            "macro": macro,
            "per_dataset": per_dataset,
        })

summary_json.parent.mkdir(parents=True, exist_ok=True)
summary_json.write_text(json.dumps({"rows": rows}, indent=2, sort_keys=True) + "\n")
headers = [
    "variant", "bm25_weight", "mrr@20", "ndcg@10", "recall@100",
    "map@100", "train_best_step", "train_selection", "train_eval_mrr@20",
]
with summary_tsv.open("w", encoding="utf-8") as handle:
    handle.write("\t".join(headers) + "\n")
    for row in rows:
        macro = row["macro"]
        values = [
            row["variant"],
            row["bm25_weight"],
            macro["mrr@20"],
            macro["ndcg@10"],
            macro["recall@100"],
            macro["map@100"],
            row["train_best_step"],
            row["train_selection"],
            row["train_eval_mrr@20"],
        ]
        handle.write("\t".join(str(value) for value in values) + "\n")
print(json.dumps({"summary_json": str(summary_json), "summary_tsv": str(summary_tsv), "rows": rows}, indent=2, sort_keys=True))
PY
}

main() {
  for variant in noharm02 noharm05; do
    run_train_variant "${variant}"
    run_m311_variant "${variant}"
  done
  summarize_results
  echo "---- host GPU state after run ----"
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
  echo "==== Q1 H160 objective noharm v1 done $(date -Is) ===="
}

main "$@"
