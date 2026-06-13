#!/usr/bin/env bash

set -euo pipefail

export RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d1-m150subset-q500-v1}"
export REPORT_ROOT="${REPORT_ROOT:-$RUN_ROOT/_report}"
export SESSION="${SESSION:-ii42_m160a_stage_d1_m150subset_q500_v1}"
export CONTAINER="${CONTAINER:-$SESSION}"
export LOG="${LOG:-/home/huoju/leask/logs/$SESSION.log}"

export MODE="${MODE:-stage2}"
export EVAL_D0="${EVAL_D0:-1}"
export REUSE_EXTERNAL_EVALS="${REUSE_EXTERNAL_EVALS:-0}"

export EVAL_CORPUS="${EVAL_CORPUS:-/home/huoju/leask/runs/ii42-m160a-stage-d1-m150-subset-q500-eval-corpus-v1}"
export D0_EVAL_JSON="${D0_EVAL_JSON:-$RUN_ROOT/d0_full_corpus_eval_top1000/m110_full_corpus_index_eval.json}"
export D0_FOLLOWUP_JSON="${D0_FOLLOWUP_JSON:-$RUN_ROOT/d0_followup/m160_followup_geometry_probe.json}"
export FULL_EVAL_BM25_RANKINGS_CACHE="${FULL_EVAL_BM25_RANKINGS_CACHE:-$RUN_ROOT/d0_full_corpus_eval_top1000/m110_full_corpus_rankings.jsonl}"

export STAGE_D_ROOT="${STAGE_D_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d-v1}"
export STAGE_D1_SOURCE_ROOT="${STAGE_D1_SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d1-lowcost-v1}"
export STAGE_D1_INTERP_SOURCE_ROOT="${STAGE_D1_INTERP_SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d1-lowcost-v1}"

export SWEEP_VARIANTS="${SWEEP_VARIANTS:-d4,d5,d6,d7}"
export SWEEP_STEPS="${SWEEP_STEPS:-100,250,500,750,1000,1500,2000,3000,6000,9000}"
export INTERP_TARGETS="${INTERP_TARGETS:-d2,d4,d6,d7}"
export INTERP_ALPHAS="${INTERP_ALPHAS:-0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.70}"
export HELDOUT_BM25_RANKINGS_CACHE_ROOT="${HELDOUT_BM25_RANKINGS_CACHE_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d1-lowcost-v1/d4_heldout_top1000}"

exec /home/huoju/Work/II-42-dev/scripts/run_ii42_m160a_stage_d1_local.sh
