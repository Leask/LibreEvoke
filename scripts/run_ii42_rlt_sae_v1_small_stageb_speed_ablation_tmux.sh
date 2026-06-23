#!/usr/bin/env bash

set -euo pipefail

# Short Stage-B speed ablation for RLT-SAE v1 small.
# Runs sequential docker jobs inside one detached tmux session.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
BASE_RUN="${BASE_RUN:-ii42-m160a-stageb-direct-c6-official-dense-miss-v1}"
STAGE_A_RUN="${STAGE_A_RUN:-ii42-rlt-sae-v1-small-stagea-v1}"
SPEED_RUN_PREFIX="${SPEED_RUN_PREFIX:-ii42-rlt-sae-v1-small-stagea1k-speed}"

SESSION="${SESSION:-ii42_rlt_sae_v1_small_stageb_speed_ablation}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"
HOST_SCRIPT="${HOST_SCRIPT:-$LOG_ROOT/$SESSION.host.sh}"

if [ -z "${INIT_CHECKPOINT:-}" ]; then
    INIT_CHECKPOINT="$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_best.pt"
fi

STAGE_C_STEPS_VALUE="${STAGE_C_STEPS:-80}"
STAGE_C_ST_AFTER_VALUE="${STAGE_C_ST_AFTER:-48}"
STAGE_C_EVAL_EVERY_VALUE="${STAGE_C_EVAL_EVERY:-40}"
STAGE_C_BATCH_SIZE_VALUE="${STAGE_C_BATCH_SIZE:-10}"
STAGE_C_EVAL_BATCH_SIZE_VALUE="${STAGE_C_EVAL_BATCH_SIZE:-64}"
STAGE_C_LR_VALUE="${STAGE_C_LR:-5.0e-6}"
STAGE_C_CANDIDATE_K_VALUE="${STAGE_C_CANDIDATE_K:-160}"
STAGE_C_N_FEATURES_VALUE="${STAGE_C_N_FEATURES:-16384}"
STAGE_C_FEATURE_K_VALUE="${STAGE_C_FEATURE_K:-64}"
STAGE_C_QUERY_FEATURE_K_VALUE="${STAGE_C_QUERY_FEATURE_K:-32}"
STAGE_C_DOC_FEATURE_K_VALUE="${STAGE_C_DOC_FEATURE_K:-64}"
STAGE_C_QUERY_ACTIVE_K_VALUE="${STAGE_C_QUERY_ACTIVE_K:-32}"
STAGE_C_DOC_ACTIVE_K_VALUE="${STAGE_C_DOC_ACTIVE_K:-64}"
STAGE_C_TRAIN_EXTRA_ARGS_VALUE="${STAGE_C_TRAIN_EXTRA_ARGS:---fusion-normalize-sae --weighted-row-sampling --freeze-fusion-scales --initial-sae-scale 1.0 --initial-bm25-scale 0.45 --sae-score-mode latent_bm25 --latent-bm25-tf-transform sqrt --latent-bm25-query-transform sqrt --latent-bm25-length-mode sum --loss-recall 0.0 --loss-single-ce 0.0 --loss-multi-ce 1.0 --loss-teacher-kl 0.0 --loss-complement 0.0 --loss-final-hard-pairwise 0.15 --loss-sae-hard-pairwise 0.10 --loss-reconstruction 0.0 --loss-k-budget 0.001 --loss-scale-regularization 0.0 --selection-hit-k 20 --selection-hit-weight 1.3 --selection-mrr-weight 0.8 --selection-scale-drift-weight 0.0 --no-initial-eval}"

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

export SPEED_RUN_PREFIX="$SPEED_RUN_PREFIX"

run_variant() {
    local suffix="\$1"
    local accel_args="\$2"
    local run_name="\${SPEED_RUN_PREFIX}-\${suffix}"
    local session_name="ii42_rlt_sae_v1_small_speed_\${suffix}"

    echo "== \$(date -Is) start \$suffix =="
    REMOTE_ROOT="$REMOTE_ROOT" \\
    REPO_DIR="$REPO_DIR" \\
    RUNS_ROOT="$RUNS_ROOT" \\
    BASE_RUN="$BASE_RUN" \\
    STAGE_C_RUN="\$run_name" \\
    SESSION="\$session_name" \\
    INIT_CHECKPOINT="$INIT_CHECKPOINT" \\
    OUTPUT_DIR="$RUNS_ROOT/\$run_name" \\
    EVAL_OUTPUT="$RUNS_ROOT/\$run_name-full-corpus-eval" \\
    SKIP_FULL_EVAL=1 \\
    STAGE_C_STEPS="$STAGE_C_STEPS_VALUE" \\
    STAGE_C_ST_AFTER="$STAGE_C_ST_AFTER_VALUE" \\
    STAGE_C_EVAL_EVERY="$STAGE_C_EVAL_EVERY_VALUE" \\
    STAGE_C_BATCH_SIZE="$STAGE_C_BATCH_SIZE_VALUE" \\
    STAGE_C_EVAL_BATCH_SIZE="$STAGE_C_EVAL_BATCH_SIZE_VALUE" \\
    STAGE_C_LR="$STAGE_C_LR_VALUE" \\
    STAGE_C_CANDIDATE_K="$STAGE_C_CANDIDATE_K_VALUE" \\
    STAGE_C_N_FEATURES="$STAGE_C_N_FEATURES_VALUE" \\
    STAGE_C_FEATURE_K="$STAGE_C_FEATURE_K_VALUE" \\
    STAGE_C_QUERY_FEATURE_K="$STAGE_C_QUERY_FEATURE_K_VALUE" \\
    STAGE_C_DOC_FEATURE_K="$STAGE_C_DOC_FEATURE_K_VALUE" \\
    STAGE_C_QUERY_ACTIVE_K="$STAGE_C_QUERY_ACTIVE_K_VALUE" \\
    STAGE_C_DOC_ACTIVE_K="$STAGE_C_DOC_ACTIVE_K_VALUE" \\
    STAGE_C_ACCEL_ARGS="\$accel_args" \\
    STAGE_C_TRAIN_EXTRA_ARGS="$STAGE_C_TRAIN_EXTRA_ARGS_VALUE" \\
    "$SCRIPT_DIR/run_ii42_m160a_stageb_direct_c6_official_dense_miss_local_continue.sh"
    echo "== \$(date -Is) done \$suffix =="
}

run_variant "fp32_adamw" "--amp-dtype none --matmul-precision highest --optimizer-fused off --torch-compile off"
run_variant "bf16_fused" "--amp-dtype bf16 --matmul-precision high --optimizer-fused auto --torch-compile off"
run_variant "bf16_fused_compile" "--amp-dtype bf16 --matmul-precision high --optimizer-fused auto --torch-compile on --torch-compile-mode reduce-overhead"
EOF

chmod +x "$HOST_SCRIPT"
tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"

echo "started $SESSION"
echo "log=$LOG"
echo "host_script=$HOST_SCRIPT"
echo "init_checkpoint=$INIT_CHECKPOINT"
