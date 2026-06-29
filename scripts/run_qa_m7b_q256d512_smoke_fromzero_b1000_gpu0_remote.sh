#!/usr/bin/env bash
set -Eeuo pipefail

# M7b q256/d512 capacity smoke.
# Reuses the q224/d448 smoke wrapper with only capacity/run metadata changed.

export RUN_NAME="${RUN_NAME:-ii42-qa-m7b-q256d512-smoke-fromzero-b1000-v1}"
export EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Qa-M7b-q256d512-smoke-fromzero-1000}"
export STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-sparsedot_ce_q256d512_retrieval100_capacity_smoke_fromzero}"
export LINEAGE="${LINEAGE:-Qa-M7b_capacity_q256d512_M6a_data_fromzero_1000_step_smoke}"
export LOG_LABEL="${LOG_LABEL:-Qa-M7b-q256d512-smoke-fromzero-top100}"

export SESSION="${SESSION:-ii42_qa_m7b_q256d512_smoke_fromzero_gpu0_b1000_v1}"
export CONTAINER="${CONTAINER:-${SESSION}_docker}"
export OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_ROOT:-/home/huoju/leask/runs}/${RUN_NAME}}"
export LOG_PATH="${LOG_PATH:-${LOG_ROOT:-/home/huoju/leask/logs}/${SESSION}.log}"
export HOST_SCRIPT="${HOST_SCRIPT:-${LOG_ROOT:-/home/huoju/leask/logs}/${SESSION}.host.sh}"

export FEATURE_K="${FEATURE_K:-256}"
export COVERAGE_QUERY_ACTIVE_K="${COVERAGE_QUERY_ACTIVE_K:-256}"
export COVERAGE_DOC_ACTIVE_K="${COVERAGE_DOC_ACTIVE_K:-512}"
export MULTIACTIVE_WIDE_QUERY_K="${MULTIACTIVE_WIDE_QUERY_K:-256}"
export MULTIACTIVE_WIDE_DOC_K="${MULTIACTIVE_WIDE_DOC_K:-512}"

exec bash "$(dirname "$0")/run_qa_m7b_q224d448_smoke_fromzero_b1000_gpu0_remote.sh"
