#!/usr/bin/env bash

set -euo pipefail

# E3: RLT-SAE v1 small Stage-B with candidate_k=192.
#
# This runner assumes the matching candidate surface has already been prepared
# by run_ii42_rlt_sae_v1_small_e3_candidate192_surface_prep_tmux.sh. It keeps
# the RLT scorer/loss settings fixed and isolates the wider candidate surface.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"

SURFACE_RUN="${SURFACE_RUN:-ii42-rlt-sae-v1-small-e3-candidate192-c6surface-v1}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$SURFACE_RUN-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$SURFACE_RUN-eval-candidate-rows}"

INIT_CHECKPOINT="${INIT_CHECKPOINT:-$RUNS_ROOT/ii42-rlt-sae-v1-small-latentbm25-stageb-v1/bm25sae_stageb_best.pt}"
STAGE_C_RUN="${STAGE_C_RUN:-ii42-rlt-sae-v1-small-latentbm25-stageb-e3-candidate192-sweep2000-v1}"
SESSION="${SESSION:-ii42_rlt_sae_v1_small_stageb_e3_candidate192_sweep2000_v1}"

for required_path in \
    "$TRAIN_ROWS/candidate_rows.jsonl" \
    "$TRAIN_ROWS/documents.jsonl" \
    "$TRAIN_ROWS/queries.jsonl" \
    "$EVAL_ROWS/candidate_rows.jsonl" \
    "$EVAL_ROWS/documents.jsonl" \
    "$EVAL_ROWS/queries.jsonl" \
    "$INIT_CHECKPOINT"
do
    if [ ! -s "$required_path" ]; then
        echo "missing E3 input: $required_path" >&2
        echo "Run scripts/run_ii42_rlt_sae_v1_small_e3_candidate192_surface_prep_tmux.sh first." >&2
        exit 1
    fi
done

env \
    BASE_RUN="$SURFACE_RUN" \
    INIT_CHECKPOINT="$INIT_CHECKPOINT" \
    STAGE_C_RUN="$STAGE_C_RUN" \
    SESSION="$SESSION" \
    STAGE_C_STEPS="${STAGE_C_STEPS:-2000}" \
    STAGE_C_ST_AFTER="${STAGE_C_ST_AFTER:-500}" \
    STAGE_C_EVAL_EVERY="${STAGE_C_EVAL_EVERY:-500}" \
    STAGE_C_LR="${STAGE_C_LR:-3.0e-6}" \
    STAGE_C_CANDIDATE_K="${STAGE_C_CANDIDATE_K:-192}" \
    SKIP_FULL_EVAL="${SKIP_FULL_EVAL:-1}" \
    STAGE_C_EXTRA_ARGS="${STAGE_C_EXTRA_ARGS:---loss-final-bm25-noharm 0.0 --loss-sae-bm25-noharm 0.0 --save-checkpoint-steps 500,1000,1500,2000}" \
    "$SCRIPT_DIR/run_ii42_rlt_sae_v1_small_stageb_local_tmux.sh"
