#!/usr/bin/env bash
set -euo pipefail

# M548 stays before BM25/search-aware training.  It reuses the M547
# dense-only evaluator with a broader monotonic-gamma frontier so the
# M546 output compiler can be validated as a standalone stage-one surface.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m548-bm25-pre-monotonic-frontier-v1}"
export RUN_NAME="${RUN_NAME:-broad10_gamma_frontier_v1}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"

export GAMMAS="${GAMMAS:-gamma_1p005:1.005,gamma_1p010:1.010,gamma_1p015:1.015,gamma_1p020:1.020,gamma_1p025:1.025,gamma_1p025625:1.02562527,gamma_1p030:1.030,gamma_1p040:1.040,gamma_1p050:1.050}"
export JSON_NAME="${JSON_NAME:-m548_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m548_${RUN_NAME}.md}"

bash scripts/run_m547_stage1_dense_only_retrieval_spark.sh
