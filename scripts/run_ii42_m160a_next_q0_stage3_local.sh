#!/usr/bin/env bash

set -euo pipefail

# Run Stage-3 Q0 oracle action distillation locally.
#
# Long runs should be launched in tmux, e.g.
#   tmux new-session -d -s ii42_m160a_next_q0_stage3_local \
#     "cd /home/huoju/Work/II-42-dev && bash scripts/run_ii42_m160a_next_q0_stage3_local.sh"
#
# Controls:
#   ONLY=targets-train|targets-eval|q0-r4   run one phase
#   REUSE_TARGETS=1                         skip target generation if jsonl exists
#   DRY_RUN=1                               print resolved config and stop
#   TARGET_TRAIN_MAX_ROWS=64                smoke target generation
#   TARGET_EVAL_MAX_ROWS=32                 smoke target generation
#   Q0_STEPS=10                             smoke Q0 training

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$WORKSPACE}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-m160a-next-q0-stage3-v1}"
SESSION="${SESSION:-ii42_m160a_next_q0_stage3_local}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/ii42-m160a-p1-hardrows-v2-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/ii42-m160a-p1-hardrows-v2-eval-candidate-rows}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-$RUNS_ROOT/ii42-m160a-next-p1-qasym-bias-temp-scalar-v2/bm25sae_stageb_step3000.pt}"

TARGET_ROOT="${TARGET_ROOT:-$RUNS_ROOT/ii42-m160a-next-q0-stage3-targets-v1}"
TRAIN_TARGET_DIR="${TRAIN_TARGET_DIR:-$TARGET_ROOT/train}"
EVAL_TARGET_DIR="${EVAL_TARGET_DIR:-$TARGET_ROOT/harddev}"
Q0_OUTPUT_DIR="${Q0_OUTPUT_DIR:-$RUNS_ROOT/ii42-m160a-next-q0-lora-r4-gated-v1}"

TARGET_TRAIN_MAX_ROWS="${TARGET_TRAIN_MAX_ROWS:-0}"
TARGET_EVAL_MAX_ROWS="${TARGET_EVAL_MAX_ROWS:-0}"
TARGET_DOC_BATCH_SIZE="${TARGET_DOC_BATCH_SIZE:-2048}"
TARGET_QUERY_BATCH_SIZE="${TARGET_QUERY_BATCH_SIZE:-32}"

Q0_STEPS="${Q0_STEPS:-1000}"
Q0_BATCH_SIZE="${Q0_BATCH_SIZE:-12}"
Q0_EVAL_BATCH_SIZE="${Q0_EVAL_BATCH_SIZE:-48}"
Q0_EVAL_EVERY="${Q0_EVAL_EVERY:-100}"
Q0_LR="${Q0_LR:-0.0002}"
Q0_SEED="${Q0_SEED:-4301}"
Q0_QUERY_ADAPTER_RANK="${Q0_QUERY_ADAPTER_RANK:-4}"
Q0_QUERY_ADAPTER_ALPHA="${Q0_QUERY_ADAPTER_ALPHA:-$Q0_QUERY_ADAPTER_RANK}"
Q0_MARGIN_REPLACE="${Q0_MARGIN_REPLACE:-0.2}"
Q0_MARGIN_POS="${Q0_MARGIN_POS:-0.2}"
Q0_MARGIN_NEG="${Q0_MARGIN_NEG:-0.1}"
Q0_MARGIN_CONTRIB="${Q0_MARGIN_CONTRIB:-0.2}"
Q0_LOSS_REPLACE="${Q0_LOSS_REPLACE:-1.0}"
Q0_LOSS_POS_THRESHOLD="${Q0_LOSS_POS_THRESHOLD:-0.5}"
Q0_LOSS_NEG_THRESHOLD="${Q0_LOSS_NEG_THRESHOLD:-0.25}"
Q0_LOSS_CONTRIB="${Q0_LOSS_CONTRIB:-0.5}"
Q0_LOSS_ATOM_CE="${Q0_LOSS_ATOM_CE:-0.25}"
Q0_LOSS_BASE_DISTILL="${Q0_LOSS_BASE_DISTILL:-0.01}"
Q0_SELECTION_RATIO_PENALTY="${Q0_SELECTION_RATIO_PENALTY:-0.25}"

ONLY="${ONLY:-}"
REUSE_TARGETS="${REUSE_TARGETS:-0}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME" "$TRAIN_TARGET_DIR" "$EVAL_TARGET_DIR" "$Q0_OUTPUT_DIR"

cat <<CONFIG
Stage-3 Q0 local run
  run_name=$RUN_NAME
  train_rows=$TRAIN_ROWS
  eval_rows=$EVAL_ROWS
  init_checkpoint=$INIT_CHECKPOINT
  target_root=$TARGET_ROOT
  q0_output_dir=$Q0_OUTPUT_DIR
  q0_rank=$Q0_QUERY_ADAPTER_RANK
  q0_lr=$Q0_LR
  only=${ONLY:-all}
  reuse_targets=$REUSE_TARGETS
  log=$LOG
CONFIG

if [[ "$DRY_RUN" == "1" ]]; then
    exit 0
fi

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

docker run --rm \
    -i \
    --name "$CONTAINER" \
    --gpus all \
    --ipc=host \
    --shm-size 16g \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -e HOME=/container-home \
    -e RUN_NAME="$RUN_NAME" \
    -e TRAIN_ROWS="$TRAIN_ROWS" \
    -e EVAL_ROWS="$EVAL_ROWS" \
    -e INIT_CHECKPOINT="$INIT_CHECKPOINT" \
    -e TRAIN_TARGET_DIR="$TRAIN_TARGET_DIR" \
    -e EVAL_TARGET_DIR="$EVAL_TARGET_DIR" \
    -e Q0_OUTPUT_DIR="$Q0_OUTPUT_DIR" \
    -e TARGET_TRAIN_MAX_ROWS="$TARGET_TRAIN_MAX_ROWS" \
    -e TARGET_EVAL_MAX_ROWS="$TARGET_EVAL_MAX_ROWS" \
    -e TARGET_DOC_BATCH_SIZE="$TARGET_DOC_BATCH_SIZE" \
    -e TARGET_QUERY_BATCH_SIZE="$TARGET_QUERY_BATCH_SIZE" \
    -e Q0_STEPS="$Q0_STEPS" \
    -e Q0_BATCH_SIZE="$Q0_BATCH_SIZE" \
    -e Q0_EVAL_BATCH_SIZE="$Q0_EVAL_BATCH_SIZE" \
    -e Q0_EVAL_EVERY="$Q0_EVAL_EVERY" \
    -e Q0_LR="$Q0_LR" \
    -e Q0_SEED="$Q0_SEED" \
    -e Q0_QUERY_ADAPTER_RANK="$Q0_QUERY_ADAPTER_RANK" \
    -e Q0_QUERY_ADAPTER_ALPHA="$Q0_QUERY_ADAPTER_ALPHA" \
    -e Q0_MARGIN_REPLACE="$Q0_MARGIN_REPLACE" \
    -e Q0_MARGIN_POS="$Q0_MARGIN_POS" \
    -e Q0_MARGIN_NEG="$Q0_MARGIN_NEG" \
    -e Q0_MARGIN_CONTRIB="$Q0_MARGIN_CONTRIB" \
    -e Q0_LOSS_REPLACE="$Q0_LOSS_REPLACE" \
    -e Q0_LOSS_POS_THRESHOLD="$Q0_LOSS_POS_THRESHOLD" \
    -e Q0_LOSS_NEG_THRESHOLD="$Q0_LOSS_NEG_THRESHOLD" \
    -e Q0_LOSS_CONTRIB="$Q0_LOSS_CONTRIB" \
    -e Q0_LOSS_ATOM_CE="$Q0_LOSS_ATOM_CE" \
    -e Q0_LOSS_BASE_DISTILL="$Q0_LOSS_BASE_DISTILL" \
    -e Q0_SELECTION_RATIO_PENALTY="$Q0_SELECTION_RATIO_PENALTY" \
    -e ONLY="$ONLY" \
    -e REUSE_TARGETS="$REUSE_TARGETS" \
    -v "$CONTAINER_HOME":/container-home \
    -v "$REPO_DIR":/workspace \
    -v "$DIFFSAE_DIR":/diffsae-codex \
    -v "$REMOTE_ROOT":"$REMOTE_ROOT" \
    -w /workspace \
    "$IMAGE" \
    bash -s 2>&1 <<'CONTAINER_SCRIPT' | tee "$LOG"
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

matches_only() {
    local phase="$1"
    [[ -z "$ONLY" || "$ONLY" == "$phase" ]]
}

target_exists() {
    local path="$1"
    [[ "$REUSE_TARGETS" == "1" && -s "$path" ]]
}

run_targets_train() {
    local output="$TRAIN_TARGET_DIR/stage3_q0_targets.jsonl"
    if target_exists "$output"; then
        echo "[stage3-q0] reusing train targets: $output"
        return 0
    fi
    python3 scripts/research_sae_query_adapter_stage3_targets.py \
        --rows-root "$TRAIN_ROWS" \
        --checkpoint "$INIT_CHECKPOINT" \
        --output-dir "$TRAIN_TARGET_DIR" \
        --candidate-k 160 \
        --eval-group p1_gap \
        --max-rows "$TARGET_TRAIN_MAX_ROWS" \
        --doc-batch-size "$TARGET_DOC_BATCH_SIZE" \
        --query-batch-size "$TARGET_QUERY_BATCH_SIZE" \
        --corpus-root /home/huoju/leask/runs/m150-beir-full-pplx/fiqa \
        --corpus-root /home/huoju/leask/runs/m150-beir-full-pplx/nfcorpus \
        --corpus-root /home/huoju/leask/runs/m150-beir-full-pplx/quora \
        --corpus-root /home/huoju/leask/runs/m150-beir-full-pplx/scifact \
        --device cuda
}

run_targets_eval() {
    local output="$EVAL_TARGET_DIR/stage3_q0_targets.jsonl"
    if target_exists "$output"; then
        echo "[stage3-q0] reusing hard-dev targets: $output"
        return 0
    fi
    python3 scripts/research_sae_query_adapter_stage3_targets.py \
        --rows-root "$EVAL_ROWS" \
        --checkpoint "$INIT_CHECKPOINT" \
        --output-dir "$EVAL_TARGET_DIR" \
        --candidate-k 160 \
        --eval-group p1_gap \
        --max-rows "$TARGET_EVAL_MAX_ROWS" \
        --doc-batch-size "$TARGET_DOC_BATCH_SIZE" \
        --query-batch-size "$TARGET_QUERY_BATCH_SIZE" \
        --corpus-root /home/huoju/leask/runs/m150-beir-full-pplx/fiqa \
        --corpus-root /home/huoju/leask/runs/m150-beir-full-pplx/nfcorpus \
        --corpus-root /home/huoju/leask/runs/m150-beir-full-pplx/quora \
        --device cuda
}

run_q0_r4() {
    python3 scripts/research_sae_query_adapter_q0_train.py \
        --train-root "$TRAIN_ROWS" \
        --eval-root "$EVAL_ROWS" \
        --target-jsonl "$TRAIN_TARGET_DIR/stage3_q0_targets.jsonl" \
        --eval-target-jsonl "$EVAL_TARGET_DIR/stage3_q0_targets.jsonl" \
        --output-dir "$Q0_OUTPUT_DIR" \
        --init-checkpoint "$INIT_CHECKPOINT" \
        --run-name "$RUN_NAME" \
        --candidate-k 160 \
        --steps "$Q0_STEPS" \
        --batch-size "$Q0_BATCH_SIZE" \
        --eval-batch-size "$Q0_EVAL_BATCH_SIZE" \
        --eval-every "$Q0_EVAL_EVERY" \
        --lr "$Q0_LR" \
        --seed "$Q0_SEED" \
        --query-adapter lora \
        --query-adapter-rank "$Q0_QUERY_ADAPTER_RANK" \
        --query-adapter-alpha "$Q0_QUERY_ADAPTER_ALPHA" \
        --query-adapter-gated \
        --margin-replace "$Q0_MARGIN_REPLACE" \
        --margin-pos "$Q0_MARGIN_POS" \
        --margin-neg "$Q0_MARGIN_NEG" \
        --margin-contrib "$Q0_MARGIN_CONTRIB" \
        --loss-replace "$Q0_LOSS_REPLACE" \
        --loss-pos-threshold "$Q0_LOSS_POS_THRESHOLD" \
        --loss-neg-threshold "$Q0_LOSS_NEG_THRESHOLD" \
        --loss-contrib "$Q0_LOSS_CONTRIB" \
        --loss-atom-ce "$Q0_LOSS_ATOM_CE" \
        --loss-base-distill "$Q0_LOSS_BASE_DISTILL" \
        --selection-ratio-penalty "$Q0_SELECTION_RATIO_PENALTY" \
        --device cuda
}

if matches_only targets-train; then
    run_targets_train
fi
if matches_only targets-eval; then
    run_targets_eval
fi
if matches_only q0-r4; then
    run_q0_r4
fi
CONTAINER_SCRIPT
