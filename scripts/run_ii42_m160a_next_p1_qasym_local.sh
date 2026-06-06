#!/usr/bin/env bash

set -euo pipefail

# Run M160A P1 query/doc asymmetry experiments locally.
#
# Controls:
#   ONLY=p1-qasym-bias        run one exact key or run name
#   DRY_RUN=1                 print commands and metadata only
#   METADATA_ONLY=1           write metadata for matching runs, then stop
#   SKIP_FULL_EVAL=1          train only; passed to the underlying runner
#   STAGE_C_STEPS=...         defaults to 6000
#   P1_RUN_SUFFIX=v2          write outputs to ...-v2 instead of ...-v1
#   REPO_DIR=...              defaults to the current workspace checkout

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE_SCRIPT="$SCRIPT_DIR/run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
REPO_DIR="${REPO_DIR:-$WORKSPACE}"

BASE_RUN="${BASE_RUN:-ii42-m160a-stageb-direct-c6-official-dense-miss-v1}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$BASE_RUN-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$BASE_RUN-eval-candidate-rows}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt}"
P1_RUN_SUFFIX="${P1_RUN_SUFFIX:-v1}"

EVAL_MATRIX_ROOT="${EVAL_MATRIX_ROOT:-$RUNS_ROOT/ii42-m160a-next-p1-fixed-eval-$P1_RUN_SUFFIX}"
GEOMETRY_ROOT="${GEOMETRY_ROOT:-$RUNS_ROOT/ii42-m160a-next-p1-geometry-$P1_RUN_SUFFIX}"

STAGE_C_STEPS="${STAGE_C_STEPS:-6000}"
STAGE_C_ST_AFTER="${STAGE_C_ST_AFTER:-1}"
STAGE_C_BATCH_SIZE="${STAGE_C_BATCH_SIZE:-10}"
STAGE_C_EVAL_BATCH_SIZE="${STAGE_C_EVAL_BATCH_SIZE:-64}"
STAGE_C_CANDIDATE_K="${STAGE_C_CANDIDATE_K:-160}"
STAGE_C_EVAL_EVERY="${STAGE_C_EVAL_EVERY:-1000}"
STAGE_C_SAVE_CHECKPOINT_STEPS="${STAGE_C_SAVE_CHECKPOINT_STEPS:-1000,3000,6000}"
QUERY_ADAPTER_INIT_STD="${QUERY_ADAPTER_INIT_STD:-0.0001}"
SKIP_FULL_EVAL="${SKIP_FULL_EVAL:-0}"

ONLY="${ONLY:-}"
DRY_RUN="${DRY_RUN:-0}"
METADATA_ONLY="${METADATA_ONLY:-0}"

matches_only() {
    local key="$1"
    local run_name="$2"
    [[ -z "$ONLY" || "$ONLY" == "$key" || "$ONLY" == "$run_name" ]]
}

common_loss_args() {
    local adapter="$1"
    local rank="$2"
    local alpha="$3"
    local temperature_mode="$4"

    cat <<ARGS
--fusion-normalize-sae
--weighted-row-sampling
--freeze-fusion-scales
--initial-sae-scale 1.0
--initial-bm25-scale 0.45
--loss-recall 0.20
--loss-single-ce 0.0
--loss-multi-ce 1.0
--loss-teacher-kl 0.0
--loss-complement 0.0
--loss-final-hard-pairwise 0.0
--loss-sae-hard-pairwise 0.0
--loss-reconstruction 0.0
--loss-k-budget 0.0
--loss-scale-regularization 0.0
--target-sae-scale 1.0
--target-bm25-scale 0.45
--selection-group p1_gap
--selection-hit-k 20
--selection-hit-weight 1.3
--selection-mrr-weight 0.8
--selection-scale-drift-weight 0.0
--selection-guardrail-group all
--selection-guardrail-group category:bm25_sae_hit
--selection-guardrail-metric mrr@20
--selection-guardrail-min-delta -0.001
--query-doc-asymmetry
--freeze-doc-sae
--freeze-base-query-sae
--train-query-adapter-only
--query-adapter $adapter
--query-adapter-rank $rank
--query-adapter-alpha $alpha
--query-adapter-dropout 0.0
--query-temperature-mode $temperature_mode
--query-adapter-init-std $QUERY_ADAPTER_INIT_STD
ARGS
}

write_metadata() {
    local output_dir="$1"
    local run_key="$2"
    local run_name="$3"
    local eval_output="$4"
    local adapter="$5"
    local rank="$6"
    local alpha="$7"
    local temperature_mode="$8"
    local loss_args="$9"
    local started_at="${10}"

    mkdir -p "$output_dir"
    {
        printf 'run_key=%s\n' "$run_key"
        printf 'run_name=%s\n' "$run_name"
        printf 'phase=P1-query-doc-asymmetry\n'
        printf 'started_at=%s\n' "$started_at"
        printf 'base_checkpoint=%s\n' "$INIT_CHECKPOINT"
        printf 'init_checkpoint=%s\n' "$INIT_CHECKPOINT"
        printf 'train_rows=%s\n' "$TRAIN_ROWS"
        printf 'eval_rows=%s\n' "$EVAL_ROWS"
        printf 'output_dir=%s\n' "$output_dir"
        printf 'fixed_eval_output=%s\n' "$eval_output"
        printf 'geometry_output=%s/%s\n' "$GEOMETRY_ROOT" "$run_key"
        printf 'steps=%s\n' "$STAGE_C_STEPS"
        printf 'eval_every=%s\n' "$STAGE_C_EVAL_EVERY"
        printf 'save_checkpoint_steps=%s\n' "$STAGE_C_SAVE_CHECKPOINT_STEPS"
        printf 'candidate_k=%s\n' "$STAGE_C_CANDIDATE_K"
        printf 'batch_size=%s\n' "$STAGE_C_BATCH_SIZE"
        printf 'eval_batch_size=%s\n' "$STAGE_C_EVAL_BATCH_SIZE"
        printf 'query_adapter_type=%s\n' "$adapter"
        printf 'query_adapter_rank=%s\n' "$rank"
        printf 'query_adapter_alpha=%s\n' "$alpha"
        printf 'query_temperature_mode=%s\n' "$temperature_mode"
        printf 'query_adapter_init_std=%s\n' "$QUERY_ADAPTER_INIT_STD"
        printf 'loss_multi_ce=1.0\n'
        printf 'loss_recall=0.20\n'
        printf 'loss_teacher_kl=0.0\n'
        printf 'loss_complement=0.0\n'
        printf 'loss_final_hard_pairwise=0.0\n'
        printf 'loss_sae_hard_pairwise=0.0\n'
        printf 'loss_reconstruction=0.0\n'
        printf 'freeze_fusion_scales=true\n'
        printf 'scale_sae=1.0\n'
        printf 'scale_bm25=0.45\n'
        printf 'loss_args<<EOF\n%s\nEOF\n' "$loss_args"
    } > "$output_dir/p1_metadata.txt"
}

print_dry_run() {
    local run_key="$1"
    local run_name="$2"
    local output_dir="$3"
    local eval_output="$4"
    local loss_args="$5"

    cat <<DRY
[$run_key] $run_name
  repo_dir=$REPO_DIR
  init_checkpoint=$INIT_CHECKPOINT
  train_rows=$TRAIN_ROWS
  eval_rows=$EVAL_ROWS
  output_dir=$output_dir
  eval_output=$eval_output
  command:
    REPO_DIR=$REPO_DIR STAGE_C_RUN=$run_name SESSION=ii42_m160a_next_${run_key//-/_}_$P1_RUN_SUFFIX RUNS_ROOT=$RUNS_ROOT TRAIN_ROWS=$TRAIN_ROWS EVAL_ROWS=$EVAL_ROWS INIT_CHECKPOINT=$INIT_CHECKPOINT OUTPUT_DIR=$output_dir EVAL_OUTPUT=$eval_output STAGE_C_STEPS=$STAGE_C_STEPS STAGE_C_EVAL_EVERY=$STAGE_C_EVAL_EVERY STAGE_C_SAVE_CHECKPOINT_STEPS=$STAGE_C_SAVE_CHECKPOINT_STEPS STAGE_C_TRAIN_EXTRA_ARGS='<below>' $BASE_SCRIPT
  loss_args:
$loss_args

DRY
}

run_one() {
    local run_key="$1"
    local adapter="$2"
    local rank="$3"
    local alpha="$4"
    local temperature_mode="$5"

    local run_name="ii42-m160a-next-${run_key}-${P1_RUN_SUFFIX}"
    local output_dir="$RUNS_ROOT/$run_name"
    local eval_output="$EVAL_MATRIX_ROOT/$run_key"
    local started_at
    local loss_args

    if ! matches_only "$run_key" "$run_name"; then
        return 0
    fi

    started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    loss_args="$(common_loss_args "$adapter" "$rank" "$alpha" "$temperature_mode")"

    if [[ "$DRY_RUN" == "1" ]]; then
        print_dry_run "$run_key" "$run_name" "$output_dir" "$eval_output" "$loss_args"
        return 0
    fi

    write_metadata \
        "$output_dir" \
        "$run_key" \
        "$run_name" \
        "$eval_output" \
        "$adapter" \
        "$rank" \
        "$alpha" \
        "$temperature_mode" \
        "$loss_args" \
        "$started_at"

    if [[ "$METADATA_ONLY" == "1" ]]; then
        echo "METADATA_ONLY=1; wrote $output_dir/p1_metadata.txt"
        return 0
    fi

    (
        export REMOTE_ROOT
        export RUNS_ROOT
        export LOG_ROOT
        export REPO_DIR
        export BASE_RUN
        export STAGE_C_RUN="$run_name"
        export SESSION="ii42_m160a_next_${run_key//-/_}_$P1_RUN_SUFFIX"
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
        export STAGE_C_SAVE_CHECKPOINT_STEPS
        export SKIP_FULL_EVAL
        export STAGE_C_CLEARML_TASK_NAME="$run_name"
        export STAGE_C_TRAIN_EXTRA_ARGS="$loss_args"

        "$BASE_SCRIPT"
    )
}

run_one "p1-qasym-bias" "bias" "16" "16" "scalar"
run_one "p1-qasym-bias-temp-scalar" "bias_temp" "16" "16" "scalar"
run_one "p1-qasym-lora-r16" "lora" "16" "16" "scalar"
run_one "p1-qasym-lora-r32" "lora" "32" "32" "scalar"
