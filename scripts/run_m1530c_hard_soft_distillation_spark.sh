#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RUN_NAME="${RUN_NAME:-m1530c-hard-soft-rank8-256-v1}"
export HARD_TOP1_WEIGHT='1.0'

exec bash "${SCRIPT_DIR}/run_m1530b_shared_basis_adapter_spark.sh"
