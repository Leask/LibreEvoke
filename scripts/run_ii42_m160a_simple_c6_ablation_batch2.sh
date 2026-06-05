#!/usr/bin/env bash

set -euo pipefail

# Run M160A simple C6 Batch 2 ablations from the broad Stage-B initializer.
#
# Controls:
#   ONLY=b2-recall020   run only exact matching key or full run name
#   ONLY_SUBSTRING=1    opt in to legacy substring matching for ONLY
#   DRY_RUN=1           print the planned command and metadata, do not run
#   METADATA_ONLY=1     write metadata for matching runs, then stop
#   SKIP_FULL_EVAL=1    passed through to the underlying training script
#   RUNS_ROOT=...       passed through; defaults to /home/huoju/leask/runs
#   EVAL_MATRIX_ROOT=... fixed-profile eval root; defaults under RUNS_ROOT
#   STAGE_C_STEPS=...   defaults to 9000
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
ONLY_SUBSTRING="${ONLY_SUBSTRING:-0}"
DRY_RUN="${DRY_RUN:-0}"
METADATA_ONLY="${METADATA_ONLY:-0}"
SKIP_FULL_EVAL="${SKIP_FULL_EVAL:-0}"

common_loss_args() {
    local loss_recall="$1"
    local loss_teacher_kl="$2"
    local loss_complement="$3"
    local loss_final_hard_pairwise="$4"
    local loss_sae_hard_pairwise="$5"
    local loss_reconstruction="$6"
    local freeze_fusion_scales="$7"
    local loss_scale_regularization="$8"
    local target_sae_scale="$9"
    local target_bm25_scale="${10}"

    cat <<ARGS
--fusion-normalize-sae
--weighted-row-sampling
--initial-sae-scale 1.0
--initial-bm25-scale 0.45
--loss-recall $loss_recall
--loss-single-ce 0.0
--loss-multi-ce 1.0
--loss-teacher-kl $loss_teacher_kl
--loss-complement $loss_complement
--loss-final-hard-pairwise $loss_final_hard_pairwise
--loss-sae-hard-pairwise $loss_sae_hard_pairwise
--loss-reconstruction $loss_reconstruction
--loss-k-budget 0.0
--loss-scale-regularization $loss_scale_regularization
--target-sae-scale $target_sae_scale
--target-bm25-scale $target_bm25_scale
--selection-hit-k 20
--selection-hit-weight 1.3
--selection-mrr-weight 0.8
--selection-scale-drift-weight 0.0
ARGS

    if [[ "$freeze_fusion_scales" == "true" ]]; then
        printf '%s\n' "--freeze-fusion-scales"
    fi
}

matches_only() {
    local key="$1"
    local run_name="$2"

    if [[ -z "$ONLY" ]]; then
        return 0
    fi
    if [[ "$ONLY_SUBSTRING" == "1" ]]; then
        [[ "$key" == *"$ONLY"* || "$run_name" == *"$ONLY"* ]]
        return
    fi
    [[ "$key" == "$ONLY" || "$run_name" == "$ONLY" ]]
}

write_metadata() {
    local output_dir="$1"
    local run_key="$2"
    local run_name="$3"
    local eval_output="$4"
    local loss_args="$5"
    local started_at="$6"
    local loss_recall="$7"
    local loss_teacher_kl="$8"
    local loss_complement="$9"
    local loss_final_hard_pairwise="${10}"
    local loss_sae_hard_pairwise="${11}"
    local loss_reconstruction="${12}"
    local freeze_fusion_scales="${13}"
    local loss_scale_regularization="${14}"
    local target_sae_scale="${15}"
    local target_bm25_scale="${16}"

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
        printf 'loss_recall=%s\n' "$loss_recall"
        printf 'loss_teacher_kl=%s\n' "$loss_teacher_kl"
        printf 'loss_complement=%s\n' "$loss_complement"
        printf 'loss_final_hard_pairwise=%s\n' "$loss_final_hard_pairwise"
        printf 'loss_sae_hard_pairwise=%s\n' "$loss_sae_hard_pairwise"
        printf 'loss_reconstruction=%s\n' "$loss_reconstruction"
        printf 'loss_single_ce=0.0\n'
        printf 'loss_multi_ce=1.0\n'
        printf 'loss_k_budget=0.0\n'
        printf 'freeze_fusion_scales=%s\n' "$freeze_fusion_scales"
        printf 'initial_sae_scale=1.0\n'
        printf 'initial_bm25_scale=0.45\n'
        printf 'loss_scale_regularization=%s\n' "$loss_scale_regularization"
        printf 'target_sae_scale=%s\n' "$target_sae_scale"
        printf 'target_bm25_scale=%s\n' "$target_bm25_scale"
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
    local loss_sae_hard_pairwise="$6"
    local loss_reconstruction="$7"
    local freeze_fusion_scales="$8"
    local loss_scale_regularization="$9"
    local target_sae_scale="${10}"
    local target_bm25_scale="${11}"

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
        "$loss_final_hard_pairwise" \
        "$loss_sae_hard_pairwise" \
        "$loss_reconstruction" \
        "$freeze_fusion_scales" \
        "$loss_scale_regularization" \
        "$target_sae_scale" \
        "$target_bm25_scale")"

    if [[ "$DRY_RUN" == "1" ]]; then
        print_dry_run "$run_key" "$run_name" "$output_dir" "$eval_output" "$loss_args" "$started_at"
        return 0
    fi

    write_metadata \
        "$output_dir" \
        "$run_key" \
        "$run_name" \
        "$eval_output" \
        "$loss_args" \
        "$started_at" \
        "$loss_recall" \
        "$loss_teacher_kl" \
        "$loss_complement" \
        "$loss_final_hard_pairwise" \
        "$loss_sae_hard_pairwise" \
        "$loss_reconstruction" \
        "$freeze_fusion_scales" \
        "$loss_scale_regularization" \
        "$target_sae_scale" \
        "$target_bm25_scale"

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

# Args:
#   key recall teacher_kl complement final_hard sae_hard reconstruction
#   freeze_scales scale_reg target_sae target_bm25
run_one "b2-recall020" "0.20" "0.0" "0.0" "0.0" "0.0" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-recall100" "1.00" "0.0" "0.0" "0.0" "0.0" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-teacherkl005" "0.0" "0.05" "0.0" "0.0" "0.0" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-recall050-teacherkl005" "0.50" "0.05" "0.0" "0.0" "0.0" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-finalhard005" "0.0" "0.0" "0.0" "0.05" "0.0" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-complement010" "0.0" "0.0" "0.10" "0.0" "0.0" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-teacherkl030" "0.0" "0.30" "0.0" "0.0" "0.0" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-complement050" "0.0" "0.0" "0.50" "0.0" "0.0" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-finalhard020" "0.0" "0.0" "0.0" "0.20" "0.0" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-saehard010" "0.0" "0.0" "0.0" "0.0" "0.10" "0.0" "true" "0.0" "1.0" "0.45"
run_one "b2-recon001" "0.0" "0.0" "0.0" "0.0" "0.0" "0.001" "true" "0.0" "1.0" "0.45"
run_one "b2-recon005" "0.0" "0.0" "0.0" "0.0" "0.0" "0.005" "true" "0.0" "1.0" "0.45"
run_one "b2-unfreeze-scale" "0.0" "0.0" "0.0" "0.0" "0.0" "0.0" "false" "0.0" "1.0" "0.45"
run_one "b2-unfreeze-scale-reg001" "0.0" "0.0" "0.0" "0.0" "0.0" "0.0" "false" "0.01" "1.0" "0.45"
