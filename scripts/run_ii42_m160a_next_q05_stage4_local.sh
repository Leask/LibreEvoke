#!/usr/bin/env bash

set -euo pipefail

# Run Stage-4 Q0.5 add-focused query-adapter training locally.
#
# Long runs should be launched in tmux, e.g.
#   tmux new-session -d -s ii42_m160a_next_q05_stage4_local \
#     "cd /home/huoju/Work/II-42-dev && bash scripts/run_ii42_m160a_next_q05_stage4_local.sh"
#
# Controls:
#   ONLY=q05-add-only|q05-delayed-drop   choose Q0.5 phase
#   DRY_RUN=1                            print resolved config and stop
#   Q0_STEPS=10                          smoke training

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$WORKSPACE}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

ONLY="${ONLY:-q05-delayed-drop}"
RUN_NAME="${RUN_NAME:-ii42-m160a-next-q05-r4-delayed-v1}"
SESSION="${SESSION:-ii42_m160a_next_q05_stage4_local}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/ii42-m160a-p1-hardrows-v2-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/ii42-m160a-p1-hardrows-v2-eval-candidate-rows}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-$RUNS_ROOT/ii42-m160a-next-p1-qasym-bias-temp-scalar-v2/bm25sae_stageb_step3000.pt}"

TARGET_ROOT="${TARGET_ROOT:-$RUNS_ROOT/ii42-m160a-next-q0-stage3-targets-v1}"
TRAIN_TARGET_JSONL="${TRAIN_TARGET_JSONL:-$TARGET_ROOT/train/stage3_q0_targets.jsonl}"
EVAL_TARGET_JSONL="${EVAL_TARGET_JSONL:-$TARGET_ROOT/harddev/stage3_q0_targets.jsonl}"
Q05_OUTPUT_DIR="${Q05_OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"

Q0_STEPS="${Q0_STEPS:-1000}"
Q0_BATCH_SIZE="${Q0_BATCH_SIZE:-12}"
Q0_EVAL_BATCH_SIZE="${Q0_EVAL_BATCH_SIZE:-48}"
Q0_EVAL_EVERY="${Q0_EVAL_EVERY:-100}"
Q0_LR="${Q0_LR:-0.0002}"
Q0_SEED="${Q0_SEED:-4405}"
Q0_QUERY_ADAPTER_RANK="${Q0_QUERY_ADAPTER_RANK:-4}"
Q0_QUERY_ADAPTER_ALPHA="${Q0_QUERY_ADAPTER_ALPHA:-$Q0_QUERY_ADAPTER_RANK}"
Q0_MARGIN_REPLACE="${Q0_MARGIN_REPLACE:-0.2}"
Q0_MARGIN_POS="${Q0_MARGIN_POS:-0.2}"
Q0_MARGIN_NEG="${Q0_MARGIN_NEG:-0.1}"
Q0_MARGIN_CONTRIB="${Q0_MARGIN_CONTRIB:-0.2}"
Q0_LOSS_ADD_ABS="${Q0_LOSS_ADD_ABS:-2.0}"
Q0_LOSS_ADD_VS_DROP_DETACHED="${Q0_LOSS_ADD_VS_DROP_DETACHED:-2.0}"
Q0_LOSS_RANK_LADDER="${Q0_LOSS_RANK_LADDER:-1.0}"
Q0_LOSS_ORACLE_ATOM_CE="${Q0_LOSS_ORACLE_ATOM_CE:-0.5}"
Q0_LOSS_NEG_THRESHOLD="${Q0_LOSS_NEG_THRESHOLD:-0.25}"
Q0_LOSS_CONTRIB="${Q0_LOSS_CONTRIB:-0.5}"
Q0_LOSS_BASE_DISTILL="${Q0_LOSS_BASE_DISTILL:-0.01}"
Q05_DROP_START_STEP="${Q05_DROP_START_STEP:-300}"
Q05_CONTRIB_START_STEP="${Q05_CONTRIB_START_STEP:-700}"

DRY_RUN="${DRY_RUN:-0}"

case "$ONLY" in
    q05-add-only)
        Q0_LOSS_MODE="${Q0_LOSS_MODE:-q0_5_add_only}"
        ;;
    q05-delayed-drop)
        Q0_LOSS_MODE="${Q0_LOSS_MODE:-q0_5_delayed_drop}"
        ;;
    *)
        echo "unsupported ONLY=$ONLY" >&2
        exit 2
        ;;
esac

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME" "$Q05_OUTPUT_DIR"

cat <<CONFIG
Stage-4 Q0.5 local run
  run_name=$RUN_NAME
  train_rows=$TRAIN_ROWS
  eval_rows=$EVAL_ROWS
  init_checkpoint=$INIT_CHECKPOINT
  train_target_jsonl=$TRAIN_TARGET_JSONL
  eval_target_jsonl=$EVAL_TARGET_JSONL
  output_dir=$Q05_OUTPUT_DIR
  q0_loss_mode=$Q0_LOSS_MODE
  q0_rank=$Q0_QUERY_ADAPTER_RANK
  q0_lr=$Q0_LR
  only=$ONLY
  log=$LOG
CONFIG

if [[ "$DRY_RUN" == "1" ]]; then
    exit 0
fi

if [[ ! -s "$TRAIN_TARGET_JSONL" || ! -s "$EVAL_TARGET_JSONL" ]]; then
    echo "missing Stage-3 target jsonl; run scripts/run_ii42_m160a_next_q0_stage3_local.sh targets first" >&2
    exit 1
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
    -e TRAIN_TARGET_JSONL="$TRAIN_TARGET_JSONL" \
    -e EVAL_TARGET_JSONL="$EVAL_TARGET_JSONL" \
    -e Q05_OUTPUT_DIR="$Q05_OUTPUT_DIR" \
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
    -e Q0_LOSS_MODE="$Q0_LOSS_MODE" \
    -e Q0_LOSS_ADD_ABS="$Q0_LOSS_ADD_ABS" \
    -e Q0_LOSS_ADD_VS_DROP_DETACHED="$Q0_LOSS_ADD_VS_DROP_DETACHED" \
    -e Q0_LOSS_RANK_LADDER="$Q0_LOSS_RANK_LADDER" \
    -e Q0_LOSS_ORACLE_ATOM_CE="$Q0_LOSS_ORACLE_ATOM_CE" \
    -e Q0_LOSS_NEG_THRESHOLD="$Q0_LOSS_NEG_THRESHOLD" \
    -e Q0_LOSS_CONTRIB="$Q0_LOSS_CONTRIB" \
    -e Q0_LOSS_BASE_DISTILL="$Q0_LOSS_BASE_DISTILL" \
    -e Q05_DROP_START_STEP="$Q05_DROP_START_STEP" \
    -e Q05_CONTRIB_START_STEP="$Q05_CONTRIB_START_STEP" \
    -v "$CONTAINER_HOME":/container-home \
    -v "$REPO_DIR":/workspace \
    -v "$DIFFSAE_DIR":/diffsae-codex \
    -v "$REMOTE_ROOT":"$REMOTE_ROOT" \
    -w /workspace \
    "$IMAGE" \
    bash -s 2>&1 <<'CONTAINER_SCRIPT' | tee "$LOG"
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

python3 scripts/research_sae_query_adapter_q0_train.py \
    --train-root "$TRAIN_ROWS" \
    --eval-root "$EVAL_ROWS" \
    --target-jsonl "$TRAIN_TARGET_JSONL" \
    --eval-target-jsonl "$EVAL_TARGET_JSONL" \
    --output-dir "$Q05_OUTPUT_DIR" \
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
    --q0-loss-mode "$Q0_LOSS_MODE" \
    --margin-replace "$Q0_MARGIN_REPLACE" \
    --margin-pos "$Q0_MARGIN_POS" \
    --margin-neg "$Q0_MARGIN_NEG" \
    --margin-contrib "$Q0_MARGIN_CONTRIB" \
    --loss-add-abs "$Q0_LOSS_ADD_ABS" \
    --loss-add-vs-drop-detached "$Q0_LOSS_ADD_VS_DROP_DETACHED" \
    --loss-rank-ladder "$Q0_LOSS_RANK_LADDER" \
    --loss-oracle-atom-ce "$Q0_LOSS_ORACLE_ATOM_CE" \
    --loss-neg-threshold "$Q0_LOSS_NEG_THRESHOLD" \
    --loss-contrib "$Q0_LOSS_CONTRIB" \
    --loss-base-distill "$Q0_LOSS_BASE_DISTILL" \
    --q05-drop-start-step "$Q05_DROP_START_STEP" \
    --q05-contrib-start-step "$Q05_CONTRIB_START_STEP" \
    --save-eval-checkpoints \
    --device cuda
CONTAINER_SCRIPT
