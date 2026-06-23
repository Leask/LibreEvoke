#!/usr/bin/env bash

set -euo pipefail

# RLT-SAE v1 small Stage-B canary.
#
# This is intentionally a Stage-B-only first executable slice:
# - latent-BM25 semantic scorer
# - q/doc asymmetric TopK at train time
# - bf16 autocast, TF32, torch.compile, fused AdamW
# - existing C6 dense-miss candidate rows for a controlled baseline surface

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"

BASE_RUN="${BASE_RUN:-ii42-m160a-stageb-direct-c6-official-dense-miss-v1}"
STAGE_A_RUN="${STAGE_A_RUN:-ii42-rlt-sae-v1-small-stagea-v1}"
STAGE_C_RUN="${STAGE_C_RUN:-ii42-rlt-sae-v1-small-latentbm25-stageb-v1}"
SESSION="${SESSION:-ii42_rlt_sae_v1_small_latentbm25_stageb_v1}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"
HOST_SCRIPT="${HOST_SCRIPT:-$LOG_ROOT/$SESSION.host.sh}"
STAGE_C_CHECKPOINT_ID_VALUE="${STAGE_C_CHECKPOINT_ID:-$STAGE_C_RUN}"
STAGE_C_LINEAGE_VALUE="${STAGE_C_LINEAGE:-RLT-SAE Q1-small Stage-A + matched Stage-B continuation}"
STAGE_C_EXPERIMENT_STAGE_VALUE="${STAGE_C_EXPERIMENT_STAGE:-Q1-B}"
STAGE_C_ROWS_LABEL_VALUE="${STAGE_C_ROWS_LABEL:-$BASE_RUN}"

if [ -z "${INIT_CHECKPOINT:-}" ]; then
    INIT_CHECKPOINT="$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_best.pt"
fi

OUTPUT_DIR_VALUE="${OUTPUT_DIR:-$RUNS_ROOT/$STAGE_C_RUN}"
EVAL_OUTPUT_VALUE="${EVAL_OUTPUT:-$RUNS_ROOT/$STAGE_C_RUN-full-corpus-eval}"
STAGE_C_STEPS_VALUE="${STAGE_C_STEPS:-3000}"
STAGE_C_ST_AFTER_VALUE="${STAGE_C_ST_AFTER:-1800}"
STAGE_C_BATCH_SIZE_VALUE="${STAGE_C_BATCH_SIZE:-10}"
STAGE_C_EVAL_BATCH_SIZE_VALUE="${STAGE_C_EVAL_BATCH_SIZE:-64}"
STAGE_C_LR_VALUE="${STAGE_C_LR:-5.0e-6}"
STAGE_C_CANDIDATE_K_VALUE="${STAGE_C_CANDIDATE_K:-160}"
STAGE_C_EVAL_EVERY_VALUE="${STAGE_C_EVAL_EVERY:-250}"
STAGE_C_N_FEATURES_VALUE="${STAGE_C_N_FEATURES:-16384}"
STAGE_C_FEATURE_K_VALUE="${STAGE_C_FEATURE_K:-64}"
STAGE_C_QUERY_FEATURE_K_VALUE="${STAGE_C_QUERY_FEATURE_K:-32}"
STAGE_C_DOC_FEATURE_K_VALUE="${STAGE_C_DOC_FEATURE_K:-64}"
STAGE_C_QUERY_ACTIVE_K_VALUE="${STAGE_C_QUERY_ACTIVE_K:-32}"
STAGE_C_DOC_ACTIVE_K_VALUE="${STAGE_C_DOC_ACTIVE_K:-64}"
STAGE_C_MAX_DF_RATIO_VALUE="${STAGE_C_MAX_DF_RATIO:-0.12}"
SKIP_FULL_EVAL_VALUE="${SKIP_FULL_EVAL:-1}"
STAGE_C_ACCEL_ARGS_VALUE="${STAGE_C_ACCEL_ARGS:---amp-dtype bf16 --matmul-precision high --optimizer-fused auto --torch-compile off}"
STAGE_C_TRAIN_EXTRA_ARGS_VALUE="${STAGE_C_TRAIN_EXTRA_ARGS:---fusion-normalize-sae --weighted-row-sampling --freeze-fusion-scales --initial-sae-scale 1.0 --initial-bm25-scale 0.45 --sae-score-mode latent_bm25 --latent-bm25-tf-transform sqrt --latent-bm25-query-transform sqrt --latent-bm25-length-mode sum --latent-bm25-k1 1.2 --latent-bm25-b 0.75 --loss-recall 0.0 --loss-single-ce 0.0 --loss-multi-ce 1.0 --loss-teacher-kl 0.0 --loss-complement 0.0 --loss-final-hard-pairwise 0.15 --loss-sae-hard-pairwise 0.10 --loss-reconstruction 0.0 --loss-k-budget 0.001 --loss-scale-regularization 0.0 --selection-hit-k 20 --selection-hit-weight 1.3 --selection-mrr-weight 0.8 --selection-scale-drift-weight 0.0 --no-initial-eval}"
STAGE_C_EXTRA_ARGS_VALUE="${STAGE_C_EXTRA_ARGS:-}"

if [ ! -f "$INIT_CHECKPOINT" ]; then
    echo "missing RLT Stage-A checkpoint: $INIT_CHECKPOINT" >&2
    echo "Run scripts/run_ii42_rlt_sae_v1_small_stagea_local_tmux.sh first, or pass INIT_CHECKPOINT explicitly." >&2
    exit 1
fi

mkdir -p "$LOG_ROOT"

if tmux has-session -t "$SESSION" >/dev/null 2>&1; then
    echo "tmux session already exists: $SESSION" >&2
    echo "log=$LOG" >&2
    exit 1
fi

cat >"$HOST_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail

export REMOTE_ROOT="$REMOTE_ROOT"
export REPO_DIR="$REPO_DIR"
export RUNS_ROOT="$RUNS_ROOT"
export BASE_RUN="$BASE_RUN"
export TRAIN_ROWS="$TRAIN_ROWS"
export EVAL_ROWS="$EVAL_ROWS"
export STAGE_C_RUN="$STAGE_C_RUN"
export SESSION="$SESSION"
export INIT_CHECKPOINT="$INIT_CHECKPOINT"
export OUTPUT_DIR="$OUTPUT_DIR_VALUE"
export EVAL_OUTPUT="$EVAL_OUTPUT_VALUE"
export STAGE_C_CHECKPOINT_ID="$STAGE_C_CHECKPOINT_ID_VALUE"
export STAGE_C_LINEAGE="$STAGE_C_LINEAGE_VALUE"
export STAGE_C_EXPERIMENT_STAGE="$STAGE_C_EXPERIMENT_STAGE_VALUE"
export STAGE_C_ROWS_LABEL="$STAGE_C_ROWS_LABEL_VALUE"

export STAGE_C_STEPS="$STAGE_C_STEPS_VALUE"
export STAGE_C_ST_AFTER="$STAGE_C_ST_AFTER_VALUE"
export STAGE_C_BATCH_SIZE="$STAGE_C_BATCH_SIZE_VALUE"
export STAGE_C_EVAL_BATCH_SIZE="$STAGE_C_EVAL_BATCH_SIZE_VALUE"
export STAGE_C_LR="$STAGE_C_LR_VALUE"
export STAGE_C_CANDIDATE_K="$STAGE_C_CANDIDATE_K_VALUE"
export STAGE_C_EVAL_EVERY="$STAGE_C_EVAL_EVERY_VALUE"
export STAGE_C_N_FEATURES="$STAGE_C_N_FEATURES_VALUE"
export STAGE_C_FEATURE_K="$STAGE_C_FEATURE_K_VALUE"
export STAGE_C_QUERY_FEATURE_K="$STAGE_C_QUERY_FEATURE_K_VALUE"
export STAGE_C_DOC_FEATURE_K="$STAGE_C_DOC_FEATURE_K_VALUE"
export STAGE_C_QUERY_ACTIVE_K="$STAGE_C_QUERY_ACTIVE_K_VALUE"
export STAGE_C_DOC_ACTIVE_K="$STAGE_C_DOC_ACTIVE_K_VALUE"
export STAGE_C_MAX_DF_RATIO="$STAGE_C_MAX_DF_RATIO_VALUE"
export SKIP_FULL_EVAL="$SKIP_FULL_EVAL_VALUE"

export STAGE_C_ACCEL_ARGS="$STAGE_C_ACCEL_ARGS_VALUE"

export STAGE_C_TRAIN_EXTRA_ARGS="$STAGE_C_TRAIN_EXTRA_ARGS_VALUE $STAGE_C_EXTRA_ARGS_VALUE"

exec "$SCRIPT_DIR/run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh"
EOF

chmod +x "$HOST_SCRIPT"
tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"

echo "started $SESSION"
echo "log=$LOG"
echo "host_script=$HOST_SCRIPT"
echo "init_checkpoint=$INIT_CHECKPOINT"
