#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="/home/huoju/leask"
RUNS_ROOT="${REMOTE_ROOT}/runs"
SCRIPT_ROOT="${REMOTE_ROOT}/q1_train_scripts"
LOG_DIR="${REMOTE_ROOT}/logs"

Q1_ROOT="${RUNS_ROOT}/ii42-rlt-sae-q1-data-v1/embedded_candidate_roots"
TRAIN_ROOT="${TRAIN_ROOT:-${Q1_ROOT}/q1_train_pplx_candidate_root}"
EVAL_ROOT="${EVAL_ROOT:-${Q1_ROOT}/q1_gate_dev_pplx_candidate_root}"
INIT_LABEL="${INIT_LABEL:-old_init}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt}"

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
MODE="${MODE:-bench}"
RUN_PREFIX="${RUN_PREFIX:-ii42-rlt-sae-q1data-d1-${INIT_LABEL}}"
CANDIDATE_K="${CANDIDATE_K:-80}"
N_FEATURES="${N_FEATURES:-16384}"
FEATURE_K="${FEATURE_K:-64}"
QUERY_FEATURE_K="${QUERY_FEATURE_K:-32}"
DOC_FEATURE_K="${DOC_FEATURE_K:-64}"
LR="${LR:-5.0e-6}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
BENCH_BATCHES="${BENCH_BATCHES:-16 24 32}"
BENCH_STEPS="${BENCH_STEPS:-30}"
BENCH_MAX_TRAIN_ROWS="${BENCH_MAX_TRAIN_ROWS:-2048}"
BENCH_MAX_EVAL_ROWS="${BENCH_MAX_EVAL_ROWS:-512}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
TRAIN_STEPS="${TRAIN_STEPS:-2000}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-500}"
TRAIN_ST_AFTER="${TRAIN_ST_AFTER:-1}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-0}"
WEIGHTED_ROW_SAMPLING="${WEIGHTED_ROW_SAMPLING:-0}"
LOSS_RECALL="${LOSS_RECALL:-0.0}"
LOSS_SINGLE_CE="${LOSS_SINGLE_CE:-0.0}"
LOSS_MULTI_CE="${LOSS_MULTI_CE:-1.0}"
LOSS_TEACHER_KL="${LOSS_TEACHER_KL:-0.0}"
LOSS_COMPLEMENT="${LOSS_COMPLEMENT:-0.0}"
LOSS_FINAL_HARD_PAIRWISE="${LOSS_FINAL_HARD_PAIRWISE:-0.0}"
LOSS_SAE_HARD_PAIRWISE="${LOSS_SAE_HARD_PAIRWISE:-0.0}"
LOSS_FINAL_GRADED_PAIRWISE="${LOSS_FINAL_GRADED_PAIRWISE:-0.0}"
LOSS_SAE_GRADED_PAIRWISE="${LOSS_SAE_GRADED_PAIRWISE:-0.0}"
LOSS_FINAL_BM25_NOHARM="${LOSS_FINAL_BM25_NOHARM:-0.0}"
LOSS_SAE_BM25_NOHARM="${LOSS_SAE_BM25_NOHARM:-0.0}"
LOSS_RECONSTRUCTION="${LOSS_RECONSTRUCTION:-0.0}"
LOSS_K_BUDGET="${LOSS_K_BUDGET:-0.0}"
LOSS_SCALE_REGULARIZATION="${LOSS_SCALE_REGULARIZATION:-0.0}"
HARD_PAIRWISE_TOP_NEGATIVES="${HARD_PAIRWISE_TOP_NEGATIVES:-32}"
GRADED_PAIRWISE_TOP_NEGATIVES="${GRADED_PAIRWISE_TOP_NEGATIVES:-32}"
GRADED_PAIRWISE_POSITIVE_MIN_GRADE="${GRADED_PAIRWISE_POSITIVE_MIN_GRADE:-2.0}"
GRADED_PAIRWISE_NEGATIVE_MAX_GRADE="${GRADED_PAIRWISE_NEGATIVE_MAX_GRADE:-1.0}"
GRADED_PAIRWISE_MARGIN="${GRADED_PAIRWISE_MARGIN:-0.05}"
GRADED_PAIRWISE_MODE="${GRADED_PAIRWISE_MODE:-positive_vs_nonpositive}"
BM25_NOHARM_MIN_POSITIVE="${BM25_NOHARM_MIN_POSITIVE:-0.75}"
BM25_NOHARM_MARGIN="${BM25_NOHARM_MARGIN:-0.05}"
BM25_NOHARM_TOP_NEGATIVES="${BM25_NOHARM_TOP_NEGATIVES:-16}"
RUN_SUFFIX="${RUN_SUFFIX:-clean-ce-v1}"
LINEAGE_SUFFIX="${LINEAGE_SUFFIX:-clean CE}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q1-data-v1:pplx:candidate80}"

EXTRA_ARGS=()
if [[ "${INDEXED_DOC_BANK}" == "1" ]]; then
  EXTRA_ARGS+=(--indexed-doc-bank)
fi
if [[ "${WEIGHTED_ROW_SAMPLING}" == "1" ]]; then
  EXTRA_ARGS+=(--weighted-row-sampling)
fi

mkdir -p "${LOG_DIR}" "${RUNS_ROOT}"

DOCKER_BASE=(
  docker run --rm
  --gpus "device=0"
  --shm-size 8g
  --ipc=host
  --ulimit memlock=-1
  --ulimit stack=67108864
  -e CUDA_VISIBLE_DEVICES=0
  -e NVIDIA_VISIBLE_DEVICES=0
  -e PYTHONPATH="${SCRIPT_ROOT}/scripts:${REMOTE_ROOT}/diffsae-codex/src"
  -v "${REMOTE_ROOT}:${REMOTE_ROOT}"
  -w "${SCRIPT_ROOT}"
  "${IMAGE}"
)

COMMON_ARGS=(
  --train-root "${TRAIN_ROOT}"
  --eval-root "${EVAL_ROOT}"
  --init-checkpoint "${INIT_CHECKPOINT}"
  --candidate-k "${CANDIDATE_K}"
  --n-features "${N_FEATURES}"
  --feature-k "${FEATURE_K}"
  --query-feature-k "${QUERY_FEATURE_K}"
  --doc-feature-k "${DOC_FEATURE_K}"
  --lr "${LR}"
  --eval-batch-size "${EVAL_BATCH_SIZE}"
  --device cuda
  --amp-dtype bf16
  --matmul-precision high
  --optimizer-fused auto
  --torch-compile off
  --fusion-normalize-sae
  --freeze-fusion-scales
  --initial-sae-scale 1.0
  --initial-bm25-scale 0.45
  --sae-score-mode latent_bm25
  --latent-bm25-tf-transform sqrt
  --latent-bm25-query-transform sqrt
  --latent-bm25-length-mode sum
  --latent-bm25-k1 1.2
  --latent-bm25-b 0.75
  --loss-recall "${LOSS_RECALL}"
  --loss-single-ce "${LOSS_SINGLE_CE}"
  --loss-multi-ce "${LOSS_MULTI_CE}"
  --loss-teacher-kl "${LOSS_TEACHER_KL}"
  --loss-complement "${LOSS_COMPLEMENT}"
  --loss-final-hard-pairwise "${LOSS_FINAL_HARD_PAIRWISE}"
  --loss-sae-hard-pairwise "${LOSS_SAE_HARD_PAIRWISE}"
  --loss-final-graded-pairwise "${LOSS_FINAL_GRADED_PAIRWISE}"
  --loss-sae-graded-pairwise "${LOSS_SAE_GRADED_PAIRWISE}"
  --loss-final-bm25-noharm "${LOSS_FINAL_BM25_NOHARM}"
  --loss-sae-bm25-noharm "${LOSS_SAE_BM25_NOHARM}"
  --loss-reconstruction "${LOSS_RECONSTRUCTION}"
  --loss-k-budget "${LOSS_K_BUDGET}"
  --loss-scale-regularization "${LOSS_SCALE_REGULARIZATION}"
  --hard-pairwise-top-negatives "${HARD_PAIRWISE_TOP_NEGATIVES}"
  --graded-pairwise-top-negatives "${GRADED_PAIRWISE_TOP_NEGATIVES}"
  --graded-pairwise-positive-min-grade "${GRADED_PAIRWISE_POSITIVE_MIN_GRADE}"
  --graded-pairwise-negative-max-grade "${GRADED_PAIRWISE_NEGATIVE_MAX_GRADE}"
  --graded-pairwise-margin "${GRADED_PAIRWISE_MARGIN}"
  --graded-pairwise-mode "${GRADED_PAIRWISE_MODE}"
  --bm25-noharm-min-positive "${BM25_NOHARM_MIN_POSITIVE}"
  --bm25-noharm-margin "${BM25_NOHARM_MARGIN}"
  --bm25-noharm-top-negatives "${BM25_NOHARM_TOP_NEGATIVES}"
  --selection-hit-k 20
  --selection-hit-weight 1.0
  --selection-mrr-weight 1.0
  --selection-scale-drift-weight 0.0
  --no-initial-eval
  --lineage "RLT-SAE Q1-DATA ${INIT_LABEL} + Q1-DATA ${LINEAGE_SUFFIX}"
  --experiment-stage "Q1-DATA-${INIT_LABEL}"
  --stage-b-rows-label "${STAGE_B_ROWS_LABEL}"
)

check_inputs() {
  for path in \
    "${TRAIN_ROOT}/candidate_rows.jsonl" \
    "${TRAIN_ROOT}/documents.jsonl" \
    "${TRAIN_ROOT}/queries.jsonl" \
    "${EVAL_ROOT}/candidate_rows.jsonl" \
    "${EVAL_ROOT}/documents.jsonl" \
    "${EVAL_ROOT}/queries.jsonl" \
    "${INIT_CHECKPOINT}"
  do
    if [[ ! -s "${path}" ]]; then
      echo "missing input: ${path}" >&2
      exit 1
    fi
  done
}

gpu_guard() {
  echo "---- host GPU state ----"
  nvidia-smi
  echo "---- container CUDA guard ----"
  "${DOCKER_BASE[@]}" python3 -c '
import torch
assert torch.cuda.is_available(), "CUDA is not available"
count = torch.cuda.device_count()
assert count == 1, f"container must see exactly one GPU, saw {count}"
print("container_device_count", count)
print("container_device_name", torch.cuda.get_device_name(0))
'
}

run_stageb() {
  local run_name="$1"
  local output_dir="$2"
  local batch_size="$3"
  local steps="$4"
  local eval_every="$5"
  local st_after="$6"
  local max_train_rows="$7"
  local max_eval_rows="$8"
  local save_steps="$9"

  mkdir -p "${output_dir}"
  echo "---- stageb ${run_name} start $(date -Is) ----"
  echo "output_dir=${output_dir}"
  echo "batch_size=${batch_size} steps=${steps} eval_every=${eval_every} st_after=${st_after}"
  "${DOCKER_BASE[@]}" \
    python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
      "${COMMON_ARGS[@]}" \
      --run-name "${run_name}" \
      --checkpoint-id "${run_name}" \
      --output-dir "${output_dir}" \
      --batch-size "${batch_size}" \
      --steps "${steps}" \
      --eval-every "${eval_every}" \
      --st-after "${st_after}" \
      --max-train-rows "${max_train_rows}" \
      --max-eval-rows "${max_eval_rows}" \
      --save-checkpoint-steps "${save_steps}" \
      "${EXTRA_ARGS[@]}"
  echo "---- stageb ${run_name} done $(date -Is) ----"
}

summarize_bench() {
  python3 - "${RUNS_ROOT}" "${RUN_PREFIX}" <<'PY'
import json
import pathlib
import sys

runs_root = pathlib.Path(sys.argv[1])
prefix = sys.argv[2]
rows = []
for path in sorted(runs_root.glob(f"{prefix}-bench-b*/bm25sae_stageb_summary.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    best = payload.get("best_event") or {}
    batch = int(str(path.parent.name).split("-bench-b", 1)[1])
    rows.append(
        {
            "batch_size": batch,
            "elapsed_seconds": payload.get("elapsed_seconds"),
            "steps": best.get("step"),
            "seconds_per_step": (
                float(best["elapsed_seconds"]) / max(1, int(best["step"]))
                if best.get("elapsed_seconds") and best.get("step")
                else None
            ),
            "selection_metric": best.get("selection_metric"),
            "loss": best.get("loss"),
            "output_dir": str(path.parent),
        }
    )
print(json.dumps(rows, ensure_ascii=True, indent=2, sort_keys=True))
PY
}

main() {
  check_inputs
  gpu_guard
  case "${MODE}" in
    bench)
      echo "==== Q1-DATA D1 bench start $(date -Is) ===="
      for batch in ${BENCH_BATCHES}; do
        run_stageb \
          "${RUN_PREFIX}-bench-b${batch}" \
          "${RUNS_ROOT}/${RUN_PREFIX}-bench-b${batch}" \
          "${batch}" \
          "${BENCH_STEPS}" \
          "${BENCH_STEPS}" \
          1 \
          "${BENCH_MAX_TRAIN_ROWS}" \
          "${BENCH_MAX_EVAL_ROWS}" \
          ""
      done
      echo "==== bench summary ===="
      summarize_bench
      echo "==== Q1-DATA D1 bench done $(date -Is) ===="
      ;;
    train)
      echo "==== Q1-DATA D1 train start $(date -Is) ===="
      run_stageb \
        "${RUN_PREFIX}-b${TRAIN_STEPS}-${RUN_SUFFIX}" \
        "${RUNS_ROOT}/${RUN_PREFIX}-b${TRAIN_STEPS}-${RUN_SUFFIX}" \
        "${TRAIN_BATCH_SIZE}" \
        "${TRAIN_STEPS}" \
        "${TRAIN_EVAL_EVERY}" \
        "${TRAIN_ST_AFTER}" \
        0 \
        0 \
        "${TRAIN_SAVE_STEPS}"
      echo "==== Q1-DATA D1 train done $(date -Is) ===="
      ;;
    *)
      echo "unknown MODE: ${MODE}" >&2
      exit 2
      ;;
  esac
}

main "$@"
