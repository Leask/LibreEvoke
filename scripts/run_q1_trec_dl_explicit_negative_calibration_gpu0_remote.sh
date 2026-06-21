#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_trec_dl_explicit_negative_calibration_gpu0.log}"

RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-trec-dl-explicit-neg-v1}"
Q1_H160_ROOT="${Q1_H160_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean}"
Q1_TRAIN_ROOT="${Q1_TRAIN_ROOT:-${Q1_H160_ROOT}/q1_train_pplx_candidate_root_h160_clean}"
Q1_EVAL_ROOT="${Q1_EVAL_ROOT:-${Q1_H160_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"
TREC_DL_ROOT="${TREC_DL_ROOT:-${REMOTE_ROOT}/data/trec_dl}"
MSMARCO_ROOT="${MSMARCO_ROOT:-${RUNS_ROOT}/m150-beir-full-pplx-homeai/msmarco}"
QUERY_EMBED_ROOT="${QUERY_EMBED_ROOT:-${RUN_ROOT}/trec_dl_query_embeddings_pplx}"
BUILDER="${BUILDER:-${SCRIPT_ROOT}/scripts/build_q1_trec_dl_explicit_negative_roots.py}"
STAGEB_WRAPPER="${STAGEB_WRAPPER:-${SCRIPT_ROOT}/q1_stageb_d1_gpu0.sh}"
EMBED_SCRIPT_ROOT="${EMBED_SCRIPT_ROOT:-${REMOTE_ROOT}/q1_embed_scripts}"
EMBED_IMAGE="${EMBED_IMAGE:-q1-pplx-embed:st}"
MODEL_ID="${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}"

H160_CLEAN_CHECKPOINT="${H160_CLEAN_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-old_init-b2000-clean-ce-v1/bm25sae_stageb_best.pt}"

CANDIDATE_K="${CANDIDATE_K:-160}"
TRAIN_STEPS="${TRAIN_STEPS:-500}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-250,500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
TRAIN_REPEAT="${TRAIN_REPEAT:-24}"
TREC_ROW_WEIGHT="${TREC_ROW_WEIGHT:-0.5}"
MAX_POSITIVES="${MAX_POSITIVES:-16}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"
WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING:-1}"

mkdir -p "${LOG_DIR}" "${RUN_ROOT}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 TREC DL explicit-negative calibration start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "log_path=${LOG_PATH}"
echo "run_root=${RUN_ROOT}"
echo "q1_train_root=${Q1_TRAIN_ROOT}"
echo "q1_eval_root=${Q1_EVAL_ROOT}"
echo "trec_dl_root=${TREC_DL_ROOT}"
echo "msmarco_root=${MSMARCO_ROOT}"
echo "query_embed_root=${QUERY_EMBED_ROOT}"
echo "h160_clean_checkpoint=${H160_CLEAN_CHECKPOINT}"
echo "candidate_k=${CANDIDATE_K} train_steps=${TRAIN_STEPS} repeat=${TRAIN_REPEAT} row_weight=${TREC_ROW_WEIGHT}"

if [[ "${CANDIDATE_K}" != "160" ]]; then
  echo "this wrapper expects candidate_k=160; got ${CANDIDATE_K}" >&2
  exit 2
fi

for path in \
  "${Q1_TRAIN_ROOT}/candidate_rows.jsonl" \
  "${Q1_TRAIN_ROOT}/documents.jsonl" \
  "${Q1_TRAIN_ROOT}/queries.jsonl" \
  "${Q1_TRAIN_ROOT}/quality_qrels.json" \
  "${Q1_EVAL_ROOT}/candidate_rows.jsonl" \
  "${Q1_EVAL_ROOT}/documents.jsonl" \
  "${Q1_EVAL_ROOT}/queries.jsonl" \
  "${TREC_DL_ROOT}/2019/2019qrels-pass.txt" \
  "${TREC_DL_ROOT}/2019/msmarco-passagetest2019-top1000.tsv.gz" \
  "${TREC_DL_ROOT}/2020/2020qrels-pass.txt" \
  "${TREC_DL_ROOT}/2020/msmarco-passagetest2020-top1000.tsv.gz" \
  "${MSMARCO_ROOT}/documents.jsonl" \
  "${BUILDER}" \
  "${STAGEB_WRAPPER}" \
  "${EMBED_SCRIPT_ROOT}/research_sae_m130_st_embed_jsonl.py" \
  "${H160_CLEAN_CHECKPOINT}"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

echo "---- host GPU state before run ----"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

DOCKER_EMBED=(
  docker run --rm
  --gpus "device=0"
  --shm-size 8g
  --ipc=host
  -e CUDA_VISIBLE_DEVICES=0
  -e NVIDIA_VISIBLE_DEVICES=0
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
  -w "${EMBED_SCRIPT_ROOT}"
  "${EMBED_IMAGE}"
)

materialize_trec_queries() {
  mkdir -p "${QUERY_EMBED_ROOT}"
  python3 - "${TREC_DL_ROOT}" "${QUERY_EMBED_ROOT}/queries.input.jsonl" <<'PY'
import gzip
import json
import pathlib
import sys

trec_root = pathlib.Path(sys.argv[1])
output = pathlib.Path(sys.argv[2])
seen = set()
qrel_qids = set()
for year in ("2019", "2020"):
    qrels_path = trec_root / year / f"{year}qrels-pass.txt"
    with qrels_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                qrel_qids.add((year, line.split()[0]))

with output.open("w", encoding="utf-8") as dst:
    for year in ("2019", "2020"):
        path = trec_root / year / f"msmarco-test{year}-queries.tsv.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                line = line.rstrip("\n")
                if not line:
                    continue
                qid, text = line.split("\t", 1)
                if (year, qid) not in qrel_qids:
                    continue
                row_id = f"beir15:msmarco:q:{qid}"
                if row_id in seen:
                    continue
                seen.add(row_id)
                dst.write(json.dumps({
                    "id": row_id,
                    "text": text,
                    "metadata": {
                        "dataset": "msmarco",
                        "raw_id": qid,
                        "source": "trec_dl_passage",
                        "trec_year": year,
                    },
                }, ensure_ascii=True, sort_keys=True) + "\n")

print(json.dumps({"output": str(output), "queries": len(seen)}, sort_keys=True))
if len(seen) != 97:
    raise SystemExit(f"expected 97 TREC DL passage qrel queries, wrote {len(seen)}")
PY
}

embed_trec_queries() {
  materialize_trec_queries
  echo "==== embed TREC DL queries start $(date -Is) ===="
  "${DOCKER_EMBED[@]}" \
    python3 research_sae_m130_st_embed_jsonl.py \
      --input "${QUERY_EMBED_ROOT}/queries.input.jsonl" \
      --output "${QUERY_EMBED_ROOT}/queries.jsonl" \
      --model-id "${MODEL_ID}" \
      --batch-size 128 \
      --encode-buffer-size 512 \
      --device cuda \
      --trust-remote-code \
      --resume \
      --progress-every 50
  python3 - "${QUERY_EMBED_ROOT}/queries.jsonl" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
rows = 0
dim = None
with path.open(encoding="utf-8") as handle:
    for line in handle:
        if not line.strip():
            continue
        rows += 1
        payload = json.loads(line)
        dim = len(payload.get("embedding") or [])
print(json.dumps({"query_embedding_rows": rows, "embedding_dim": dim, "path": str(path)}, sort_keys=True))
if rows != 97 or dim != 1024:
    raise SystemExit("bad TREC query embedding output")
PY
  echo "==== embed TREC DL queries done $(date -Is) ===="
}

build_variant() {
  local variant="$1"
  local negative_max_grade="$2"
  echo "==== build ${variant} start $(date -Is) ===="
  python3 "${BUILDER}" \
    --variant "${variant}" \
    --trec-dl-root "${TREC_DL_ROOT}" \
    --msmarco-root "${MSMARCO_ROOT}" \
    --query-root "${QUERY_EMBED_ROOT}" \
    --q1-train-root "${Q1_TRAIN_ROOT}" \
    --q1-eval-root "${Q1_EVAL_ROOT}" \
    --output-root "${RUN_ROOT}/roots" \
    --train-years 2019 \
    --eval-years 2020 \
    --candidate-k "${CANDIDATE_K}" \
    --positive-min-grade 2 \
    --negative-max-grade "${negative_max_grade}" \
    --max-positives "${MAX_POSITIVES}" \
    --row-weight "${TREC_ROW_WEIGHT}" \
    --repeat "${TRAIN_REPEAT}"
  echo "==== build ${variant} done $(date -Is) ===="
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
groups = ((best.get("eval") or {}))
all_bm = (((groups.get("all") or {}).get("bm25_sae_model")) or {})
all_sae = (((groups.get("all") or {}).get("sae_model")) or {})
families = {
    key: value
    for key, value in groups.items()
    if str(key).startswith("family:trec_dl_explicit_negative")
}
print(json.dumps({
    "label": label,
    "summary": str(path),
    "best_step": best.get("step"),
    "selection_metric": best.get("selection_metric"),
    "all_bm25_sae_mrr20": all_bm.get("mrr@20"),
    "all_bm25_sae_hit20": all_bm.get("hit@20"),
    "all_sae_mrr20": all_sae.get("mrr@20"),
    "all_sae_hit20": all_sae.get("hit@20"),
    "loss": best.get("loss"),
    "elapsed_seconds": payload.get("elapsed_seconds"),
    "trec_families": {
        key: (value.get("bm25_sae_model") or {})
        for key, value in families.items()
    },
}, ensure_ascii=True, indent=2, sort_keys=True))
PY
}

run_train_variant() {
  local variant="$1"
  local root_variant="$2"
  local loss_final_hard_pairwise="$3"
  local train_root="${RUN_ROOT}/roots/${root_variant}/q1_overlay/train"
  local output_dir="${RUNS_ROOT}/ii42-rlt-sae-q1data-h160clean-trecdl-${variant}-b${TRAIN_STEPS}-v1"
  local run_name="ii42-rlt-sae-q1data-h160clean-trecdl-${variant}-b${TRAIN_STEPS}-v1"
  local variant_log="${LOG_DIR}/q1_trec_dl_explicit_negative_${variant}_train_gpu0.log"

  echo "==== train ${variant} start $(date -Is) ===="
  echo "train_root=${train_root}"
  echo "eval_root=${Q1_EVAL_ROOT}"
  echo "output_dir=${output_dir}"
  echo "root_variant=${root_variant}"
  echo "loss_final_hard_pairwise=${loss_final_hard_pairwise}"

  LOG_PATH="${variant_log}" \
  MODE=train \
  TRAIN_ROOT="${train_root}" \
  EVAL_ROOT="${Q1_EVAL_ROOT}" \
  INIT_LABEL=h160_clean_init \
  INIT_CHECKPOINT="${H160_CLEAN_CHECKPOINT}" \
  RUN_PREFIX="ii42-rlt-sae-q1data-h160clean-trecdl-${variant}" \
  RUN_SUFFIX="v1" \
  STAGE_B_ROWS_LABEL="q1-h160-clean+trec-dl-explicit-neg:${variant}" \
  LINEAGE_SUFFIX="H160 clean checkpoint + TREC DL explicit negative calibration ${variant}" \
  CANDIDATE_K="${CANDIDATE_K}" \
  INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
  WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
  TRAIN_STEPS="${TRAIN_STEPS}" \
  TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
  TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
  LOSS_FINAL_HARD_PAIRWISE="${loss_final_hard_pairwise}" \
  bash "${STAGEB_WRAPPER}"

  summarize_stageb "${variant}:q1_gate" "${output_dir}/bm25sae_stageb_summary.json"
  echo "==== train ${variant} done $(date -Is) ===="
}

run_trec_eval() {
  local label="$1"
  local checkpoint="$2"
  local trec_variant="$3"
  local eval_root="${RUN_ROOT}/roots/${trec_variant}/standalone/eval"
  local train_root="${RUN_ROOT}/roots/${trec_variant}/standalone/train"
  local output_dir="${RUNS_ROOT}/ii42-rlt-sae-q1data-trecdl-${label}-eval-${trec_variant}-b1-v1"
  local eval_log="${LOG_DIR}/q1_trec_dl_explicit_negative_${label}_${trec_variant}_eval_gpu0.log"

  echo "==== trec eval ${label} on ${trec_variant} start $(date -Is) ===="
  LOG_PATH="${eval_log}" \
  MODE=train \
  TRAIN_ROOT="${train_root}" \
  EVAL_ROOT="${eval_root}" \
  INIT_LABEL="${label}" \
  INIT_CHECKPOINT="${checkpoint}" \
  RUN_PREFIX="ii42-rlt-sae-q1data-trecdl-${label}-eval-${trec_variant}" \
  RUN_SUFFIX="v1" \
  STAGE_B_ROWS_LABEL="trec-dl-explicit-neg-heldout:${trec_variant}" \
  LINEAGE_SUFFIX="TREC DL heldout eval ${label} ${trec_variant}" \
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

  summarize_stageb "${label}:trec_eval:${trec_variant}" "${output_dir}/bm25sae_stageb_summary.json"
  echo "==== trec eval ${label} on ${trec_variant} done $(date -Is) ===="
}

embed_trec_queries

build_variant trec_g0_ce 0
build_variant trec_g01_ce 1

run_trec_eval h160_clean_baseline "${H160_CLEAN_CHECKPOINT}" trec_g0_ce
run_trec_eval h160_clean_baseline "${H160_CLEAN_CHECKPOINT}" trec_g01_ce

run_train_variant trec_g0_ce trec_g0_ce 0.0
run_trec_eval trec_g0_ce \
  "${RUNS_ROOT}/ii42-rlt-sae-q1data-h160clean-trecdl-trec_g0_ce-b${TRAIN_STEPS}-v1/bm25sae_stageb_best.pt" \
  trec_g0_ce

run_train_variant trec_g01_ce trec_g01_ce 0.0
run_trec_eval trec_g01_ce \
  "${RUNS_ROOT}/ii42-rlt-sae-q1data-h160clean-trecdl-trec_g01_ce-b${TRAIN_STEPS}-v1/bm25sae_stageb_best.pt" \
  trec_g01_ce

run_train_variant trec_g01_pairwise trec_g01_ce 0.10
run_trec_eval trec_g01_pairwise \
  "${RUNS_ROOT}/ii42-rlt-sae-q1data-h160clean-trecdl-trec_g01_pairwise-b${TRAIN_STEPS}-v1/bm25sae_stageb_best.pt" \
  trec_g01_ce

echo "---- host GPU state after run ----"
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
echo "==== Q1 TREC DL explicit-negative calibration done $(date -Is) ===="
