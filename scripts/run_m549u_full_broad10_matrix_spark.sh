#!/usr/bin/env bash
set -euo pipefail

# Full M549U broad10 retrieval matrix.  This reuses the M549 evaluator and
# compares the canonical M549 compiler against optional diagnostic compilers.
# Qrels are used only for scoring, not for training.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m549u-unified-output-compiler-v1}"
export RUN_NAME="${RUN_NAME:-m549u_full_broad10_matrix_seed549}"
export TRANSFORMS="${TRANSFORMS:-tail768_1p025625=tail:768:1.02562527}"
export COMPILER_CHECKPOINTS="${COMPILER_CHECKPOINTS:-}"
export COMPILER_DEVICE="${COMPILER_DEVICE:-cpu}"
export COMPILER_BATCH_SIZE="${COMPILER_BATCH_SIZE:-2048}"
export COMPRESSED_BASELINES="${COMPRESSED_BASELINES:-1}"
export PRESERVE_QREL_DOCS="${PRESERVE_QREL_DOCS:-0}"
export SEED="${SEED:-549}"

RUN_DIR="$RUN_DIR" \
RUN_NAME="$RUN_NAME" \
SHARED_ROOT="$SHARED_ROOT" \
TRANSFORMS="$TRANSFORMS" \
COMPILER_CHECKPOINTS="$COMPILER_CHECKPOINTS" \
COMPILER_DEVICE="$COMPILER_DEVICE" \
COMPILER_BATCH_SIZE="$COMPILER_BATCH_SIZE" \
COMPRESSED_BASELINES="$COMPRESSED_BASELINES" \
PRESERVE_QREL_DOCS="$PRESERVE_QREL_DOCS" \
SEED="$SEED" \
bash scripts/run_m549_piecewise_monotonic_frontier_spark.sh
