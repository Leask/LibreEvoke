#!/usr/bin/env bash

set -euo pipefail

# Stage2 E0 m311 full-corpus sweep for saved final-only noharm checkpoints.
#
# This script starts one controller tmux session. The controller launches the
# existing m311 latent-BM25 eval runner for each step checkpoint, waits for it
# to finish, then runs the policy sweep for that checkpoint's rankings.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-/home/huoju/Work/II-42-dev}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"

CHECKPOINT_RUN="${CHECKPOINT_RUN:-ii42-rlt-sae-v1-small-latentbm25-stageb-noharm-finalonly-e0-sweep2000-v1}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$RUNS_ROOT/$CHECKPOINT_RUN}"
RUN_NAME_PREFIX="${RUN_NAME_PREFIX:-$CHECKPOINT_RUN-official-latent-bm25-eval}"
STEPS="${STEPS:-500 1000 1500 2000}"
DATASETS="${DATASETS:-scifact nfcorpus fiqa}"

SESSION="${SESSION:-ii42_rlt_sae_v1_small_e0_m311_checkpoint_sweep_v1}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"
HOST_SCRIPT="${HOST_SCRIPT:-$LOG_ROOT/$SESSION.host.sh}"
CHILD_SESSION_PREFIX="${CHILD_SESSION_PREFIX:-${SESSION}_step}"
CHILD_LOG_PREFIX="${CHILD_LOG_PREFIX:-$LOG_ROOT/${SESSION}_step}"
FORCE="${FORCE:-1}"

mkdir -p "$LOG_ROOT"

if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "missing checkpoint dir: $CHECKPOINT_DIR" >&2
    exit 1
fi

for step in $STEPS; do
    checkpoint="$CHECKPOINT_DIR/bm25sae_stageb_step${step}.pt"
    if [ ! -f "$checkpoint" ]; then
        echo "missing step checkpoint: $checkpoint" >&2
        exit 1
    fi
done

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
export LOG_ROOT="$LOG_ROOT"
export CHECKPOINT_RUN="$CHECKPOINT_RUN"
export CHECKPOINT_DIR="$CHECKPOINT_DIR"
export RUN_NAME_PREFIX="$RUN_NAME_PREFIX"
export STEPS="$STEPS"
export DATASETS="$DATASETS"
export CHILD_SESSION_PREFIX="$CHILD_SESSION_PREFIX"
export CHILD_LOG_PREFIX="$CHILD_LOG_PREFIX"
export FORCE="$FORCE"

cd "$REPO_DIR"

for STEP in \$STEPS; do
    CHECKPOINT="\$CHECKPOINT_DIR/bm25sae_stageb_step\${STEP}.pt"
    RUN_NAME="\$RUN_NAME_PREFIX-step\${STEP}"
    CHILD_SESSION="\$CHILD_SESSION_PREFIX\${STEP}"
    CHILD_LOG="\$CHILD_LOG_PREFIX\${STEP}.log"
    OUTPUT_ROOT="\$RUNS_ROOT/\$RUN_NAME"
    echo "== \$(date -Is) start m311 \$RUN_NAME =="
    env \\
        CHECKPOINT="\$CHECKPOINT" \\
        RUN_NAME="\$RUN_NAME" \\
        SESSION="\$CHILD_SESSION" \\
        LOG="\$CHILD_LOG" \\
        DATASETS="\$DATASETS" \\
        FORCE="\$FORCE" \\
        "$SCRIPT_DIR/run_ii42_rlt_sae_v1_small_latent_bm25_eval_local_tmux.sh"

    while tmux has-session -t "\$CHILD_SESSION" >/dev/null 2>&1; do
        echo "== \$(date -Is) waiting \$CHILD_SESSION =="
        sleep 30
    done

    for DATASET in \$DATASETS; do
        JSON_PATH="\$OUTPUT_ROOT/\$DATASET/eval/m311_full_corpus_latent_bm25_eval.json"
        RANK_PATH="\$OUTPUT_ROOT/\$DATASET/eval/m311_full_corpus_latent_bm25_rankings.jsonl"
        if [ ! -s "\$JSON_PATH" ]; then
            echo "missing eval json after m311: \$JSON_PATH" >&2
            exit 1
        fi
        if [ ! -s "\$RANK_PATH" ]; then
            echo "missing rankings after m311: \$RANK_PATH" >&2
            exit 1
        fi
    done

    mkdir -p "\$OUTPUT_ROOT/policy_sweep"
    python3 scripts/research_sae_m311_ranking_policy_sweep.py \\
        --rankings "\$OUTPUT_ROOT/scifact/eval/m311_full_corpus_latent_bm25_rankings.jsonl" \\
        --rankings "\$OUTPUT_ROOT/nfcorpus/eval/m311_full_corpus_latent_bm25_rankings.jsonl" \\
        --rankings "\$OUTPUT_ROOT/fiqa/eval/m311_full_corpus_latent_bm25_rankings.jsonl" \\
        --domain-policy nfcorpus=bm25 \\
        --domain-policy scifact=bm25_latent_bm25_rrf \\
        --domain-policy fiqa=bm25_latent_bm25_rrf \\
        --output-json "\$OUTPUT_ROOT/policy_sweep/m311_ranking_policy_sweep.json" \\
        --output-md "\$OUTPUT_ROOT/policy_sweep/m311_ranking_policy_sweep.md"
    echo "== \$(date -Is) done m311 \$RUN_NAME =="
done
EOF

chmod +x "$HOST_SCRIPT"
tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"

echo "started $SESSION"
echo "log=$LOG"
echo "host_script=$HOST_SCRIPT"
echo "checkpoint_dir=$CHECKPOINT_DIR"
echo "run_name_prefix=$RUN_NAME_PREFIX"
echo "steps=$STEPS"
