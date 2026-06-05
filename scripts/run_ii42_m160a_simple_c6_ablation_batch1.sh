#!/usr/bin/env bash

set -euo pipefail

# Run M160A simple C6 Batch 1 ablations from the broad Stage-B initializer.
#
# Controls:
#   ONLY=b1-finalhard010   run only matching key or run name substring
#   DRY_RUN=1              print the planned command and metadata, do not run
#   METADATA_ONLY=1        write metadata for matching runs, then stop
#   SKIP_FULL_EVAL=1       passed through to the underlying training script
#   RUNS_ROOT=...          passed through; defaults to /home/huoju/leask/runs
#   EVAL_MATRIX_ROOT=...   full-corpus eval root; defaults under RUNS_ROOT
#   STAGE_C_STEPS=...      defaults to 9000
#   STAGE_C_EVAL_EVERY=... defaults to 1000

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SCRIPT="$SCRIPT_DIR/run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh"

RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
EVAL_MATRIX_ROOT="${EVAL_MATRIX_ROOT:-$RUNS_ROOT/ii42-m160a-simple-c6-ablation-fixed-eval-v1}"
BASE_RUN="${BASE_RUN:-ii42-m160a-stageb-direct-c6-official-dense-miss-v1}"
BROAD_STAGE_B_RUN="${BROAD_STAGE_B_RUN:-bm25sae-m160a-latest-stageb-direct-v1}"

TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$BASE_RUN-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$BASE_RUN-eval-candidate-rows}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-$RUNS_ROOT/$BROAD_STAGE_B_RUN/bm25sae_stageb_best.pt}"

STAGE_C_STEPS="${STAGE_C_STEPS:-9000}"
STAGE_C_ST_AFTER="${STAGE_C_ST_AFTER:-1}"
STAGE_C_BATCH_SIZE="${STAGE_C_BATCH_SIZE:-10}"
STAGE_C_EVAL_BATCH_SIZE="${STAGE_C_EVAL_BATCH_SIZE:-64}"
STAGE_C_CANDIDATE_K="${STAGE_C_CANDIDATE_K:-160}"
STAGE_C_EVAL_EVERY="${STAGE_C_EVAL_EVERY:-1000}"

ONLY="${ONLY:-}"
DRY_RUN="${DRY_RUN:-0}"
METADATA_ONLY="${METADATA_ONLY:-0}"
SKIP_FULL_EVAL="${SKIP_FULL_EVAL:-0}"

common_loss_args() {
    local loss_recall="$1"
    local loss_teacher_kl="$2"
    local loss_complement="$3"
    local loss_final_hard_pairwise="$4"

    cat <<ARGS
--fusion-normalize-sae
--weighted-row-sampling
--freeze-fusion-scales
--initial-sae-scale 1.0
--initial-bm25-scale 0.45
--loss-recall $loss_recall
--loss-single-ce 0.0
--loss-multi-ce 1.0
--loss-teacher-kl $loss_teacher_kl
--loss-complement $loss_complement
--loss-final-hard-pairwise $loss_final_hard_pairwise
--loss-sae-hard-pairwise 0.0
--loss-reconstruction 0.0
--loss-k-budget 0.0
--loss-scale-regularization 0.0
--selection-hit-k 20
--selection-hit-weight 1.3
--selection-mrr-weight 0.8
--selection-scale-drift-weight 0.0
ARGS
}

matches_only() {
    local key="$1"
    local run_name="$2"

    if [[ -z "$ONLY" ]]; then
        return 0
    fi
    [[ "$key" == *"$ONLY"* || "$run_name" == *"$ONLY"* ]]
}

write_metadata() {
    local output_dir="$1"
    local run_key="$2"
    local run_name="$3"
    local eval_output="$4"
    local loss_args="$5"
    local started_at="$6"

    mkdir -p "$output_dir"
    {
        printf 'run_key=%s\n' "$run_key"
        printf 'run_name=%s\n' "$run_name"
        printf 'started_at=%s\n' "$started_at"
        printf 'init_checkpoint=%s\n' "$INIT_CHECKPOINT"
        printf 'train_rows=%s\n' "$TRAIN_ROWS"
        printf 'eval_rows=%s\n' "$EVAL_ROWS"
        printf 'eval_output=%s\n' "$eval_output"
        printf 'eval_matrix_root=%s\n' "$EVAL_MATRIX_ROOT"
        printf 'steps=%s\n' "$STAGE_C_STEPS"
        printf 'eval_every=%s\n' "$STAGE_C_EVAL_EVERY"
        printf 'candidate_k=%s\n' "$STAGE_C_CANDIDATE_K"
        printf 'batch_size=%s\n' "$STAGE_C_BATCH_SIZE"
        printf 'eval_batch_size=%s\n' "$STAGE_C_EVAL_BATCH_SIZE"
        printf 'skip_full_eval=%s\n' "$SKIP_FULL_EVAL"
        printf 'loss_args<<EOF\n%s\nEOF\n' "$loss_args"
    } > "$output_dir/ablation_metadata.txt"
}

print_dry_run() {
    local run_key="$1"
    local run_name="$2"
    local output_dir="$3"
    local eval_output="$4"
    local loss_args="$5"
    local started_at="$6"

    cat <<DRY
[$run_key] $run_name
  started_at=$started_at
  init_checkpoint=$INIT_CHECKPOINT
  train_rows=$TRAIN_ROWS
  eval_rows=$EVAL_ROWS
  output_dir=$output_dir
  eval_output=$eval_output
  eval_matrix_root=$EVAL_MATRIX_ROOT
  steps=$STAGE_C_STEPS eval_every=$STAGE_C_EVAL_EVERY candidate_k=$STAGE_C_CANDIDATE_K batch_size=$STAGE_C_BATCH_SIZE eval_batch_size=$STAGE_C_EVAL_BATCH_SIZE
  SKIP_FULL_EVAL=$SKIP_FULL_EVAL
  command:
    STAGE_C_RUN=$run_name SESSION=${run_key//-/_} RUNS_ROOT=$RUNS_ROOT TRAIN_ROWS=$TRAIN_ROWS EVAL_ROWS=$EVAL_ROWS INIT_CHECKPOINT=$INIT_CHECKPOINT OUTPUT_DIR=$output_dir EVAL_OUTPUT=$eval_output STAGE_C_STEPS=$STAGE_C_STEPS STAGE_C_EVAL_EVERY=$STAGE_C_EVAL_EVERY STAGE_C_CANDIDATE_K=$STAGE_C_CANDIDATE_K STAGE_C_BATCH_SIZE=$STAGE_C_BATCH_SIZE STAGE_C_EVAL_BATCH_SIZE=$STAGE_C_EVAL_BATCH_SIZE SKIP_FULL_EVAL=$SKIP_FULL_EVAL STAGE_C_TRAIN_EXTRA_ARGS='<below>' $BASE_SCRIPT
  loss_args:
$loss_args

DRY
}

run_one() {
    local run_key="$1"
    local loss_recall="$2"
    local loss_teacher_kl="$3"
    local loss_complement="$4"
    local loss_final_hard_pairwise="$5"

    local run_name="ii42-m160a-stageb-direct-c6-simple-ablate-${run_key}-v1"
    local output_dir="$RUNS_ROOT/$run_name"
    local eval_output="$EVAL_MATRIX_ROOT/$run_key"
    local session="${run_key//-/_}"
    local started_at
    local loss_args

    if ! matches_only "$run_key" "$run_name"; then
        return 0
    fi

    started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    loss_args="$(common_loss_args \
        "$loss_recall" \
        "$loss_teacher_kl" \
        "$loss_complement" \
        "$loss_final_hard_pairwise")"

    if [[ "$DRY_RUN" == "1" ]]; then
        print_dry_run "$run_key" "$run_name" "$output_dir" "$eval_output" "$loss_args" "$started_at"
        return 0
    fi

    write_metadata "$output_dir" "$run_key" "$run_name" "$eval_output" "$loss_args" "$started_at"

    if [[ "$METADATA_ONLY" == "1" ]]; then
        echo "METADATA_ONLY=1; wrote $output_dir/ablation_metadata.txt"
        return 0
    fi

    (
        export RUNS_ROOT
        export EVAL_MATRIX_ROOT
        export BASE_RUN
        export STAGE_C_RUN="$run_name"
        export SESSION="ii42_m160a_simple_c6_ablation_${session}_v1"
        export TRAIN_ROWS
        export EVAL_ROWS
        export INIT_CHECKPOINT
        export OUTPUT_DIR="$output_dir"
        export EVAL_OUTPUT="$eval_output"
        export STAGE_C_STEPS
        export STAGE_C_ST_AFTER
        export STAGE_C_BATCH_SIZE
        export STAGE_C_EVAL_BATCH_SIZE
        export STAGE_C_CANDIDATE_K
        export STAGE_C_EVAL_EVERY
        export SKIP_FULL_EVAL
        export STAGE_C_CLEARML_TASK_NAME="$run_name"
        export STAGE_C_TRAIN_EXTRA_ARGS="$loss_args"

        "$BASE_SCRIPT"
    )
}

run_one "b1-finalhard010" "0.0" "0.0" "0.0" "0.10"
run_one "b1-teacherkl015" "0.0" "0.15" "0.0" "0.0"
run_one "b1-complement025" "0.0" "0.0" "0.25" "0.0"
run_one "b1-recall050" "0.50" "0.0" "0.0" "0.0"
