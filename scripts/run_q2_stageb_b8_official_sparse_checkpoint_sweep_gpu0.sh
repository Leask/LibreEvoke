#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B8 official sparse-dot full-corpus sweep.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

B8_MODE="${B8_MODE:-query}"
B8_GAMMA="${B8_GAMMA:-0.5}"
B8_SUFFIX="${B8_SUFFIX:-${B8_MODE}-gamma05}"
B8_RUN="${B8_RUN:-ii42-q2-stageb-b8-idf-${B8_SUFFIX}-a1-h160-clean-ce-q64d96-b3000-v1}"

export RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b8-idf-${B8_SUFFIX}-official-sparse-checkpoint-sweep-v1}"
export SWEEP_LABEL="${SWEEP_LABEL:-Q2 Stage-B B8 IDF ${B8_SUFFIX} official sparse checkpoint sweep}"
export SUMMARY_FILENAME="${SUMMARY_FILENAME:-b8_idf_${B8_SUFFIX}_official_sparse_checkpoint_sweep_summary.json}"
export SPARSE_DOT_IDF_MODE="${SPARSE_DOT_IDF_MODE:-${B8_MODE}}"
export SPARSE_DOT_IDF_GAMMA="${SPARSE_DOT_IDF_GAMMA:-${B8_GAMMA}}"
export CHECKPOINT_SPECS="${CHECKPOINT_SPECS:-b8_step500,${RUNS_ROOT:-/home/huoju/leask/runs}/${B8_RUN}/bm25sae_stageb_step500.pt,0.75 b8_step1000,${RUNS_ROOT:-/home/huoju/leask/runs}/${B8_RUN}/bm25sae_stageb_step1000.pt,0.75 b8_step1500,${RUNS_ROOT:-/home/huoju/leask/runs}/${B8_RUN}/bm25sae_stageb_step1500.pt,0.75 b8_step2000,${RUNS_ROOT:-/home/huoju/leask/runs}/${B8_RUN}/bm25sae_stageb_step2000.pt,0.75 b8_step2500,${RUNS_ROOT:-/home/huoju/leask/runs}/${B8_RUN}/bm25sae_stageb_step2500.pt,0.75 b8_step3000,${RUNS_ROOT:-/home/huoju/leask/runs}/${B8_RUN}/bm25sae_stageb_step3000.pt,0.75}"

exec bash "${SCRIPT_DIR}/run_q2_stageb_b1_official_sparse_checkpoint_sweep_gpu0.sh"
