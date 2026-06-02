#!/usr/bin/env bash

set -euo pipefail

RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
BASE_RUN_NAME="${BASE_RUN_NAME:-bm25sae-m160a-pplx16384k96-stagea-v1}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-$RUNS_ROOT/$BASE_RUN_NAME}"

export RUN_NAME="${RUN_NAME:-bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1}"
export SESSION_NAME="${SESSION_NAME:-bm25sae_m160a_stagea_cont_e3_v1}"
export RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-$BASE_OUTPUT_DIR/bm25sae_stagea_latest.pt}"
export EPOCHS="${EPOCHS:-1}"
export MAX_STEPS="${MAX_STEPS:-50000}"
export LR="${LR:-5.0e-5}"
export TAU_START="${TAU_START:-0.35}"
export TAU_END="${TAU_END:-0.25}"
export STRAIGHT_THROUGH_AFTER_FRAC="${STRAIGHT_THROUGH_AFTER_FRAC:-0.0}"

exec "$(dirname "$0")/run_m160a_broad_neutral_stage_a_spark.sh"
