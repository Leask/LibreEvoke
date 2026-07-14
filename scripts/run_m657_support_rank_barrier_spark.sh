#!/usr/bin/env bash
set -euo pipefail

# M657 support-rank barrier:
# reuse M656 query-conditioned masked head with explicit protected-top100
# versus outside-risk rank preservation.

export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m657-support-rank-barrier-v1}"
export RUN_NAME="${RUN_NAME:-m657_support_rank_barrier_seed6571}"
export SEED="${SEED:-6571}"
export SUPPORT_RANK_WEIGHT="${SUPPORT_RANK_WEIGHT:-5.0}"
export SUPPORT_RANK_MARGIN="${SUPPORT_RANK_MARGIN:-0.01}"
export SUPPORT_RANK_NEGATIVES="${SUPPORT_RANK_NEGATIVES:-128}"
export REPORT_NAME="${REPORT_NAME:-docs/research-reports/m0600-m0699/ii42-m657-support-rank-barrier-report.md}"
export STAGE_LABEL="${STAGE_LABEL:-M657 / Support-Rank Barrier}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$REPO_ROOT"
exec bash scripts/run_m656_masked_head_spark.sh
