#!/usr/bin/env bash

set -euo pipefail

STAGE2_ROOT="${STAGE2_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d1-m150subset-q500-v1}"

export RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d1-stage3-v1}"
export REPORT_ROOT="${REPORT_ROOT:-$RUN_ROOT/_report}"
export SESSION="${SESSION:-ii42_m160a_stage_d1_stage3_v1}"
export CONTAINER="${CONTAINER:-$SESSION}"
export LOG="${LOG:-/home/huoju/leask/logs/$SESSION.log}"

export MODE="${MODE:-stage3}"
export EVAL_D0="${EVAL_D0:-0}"
export REUSE_EXTERNAL_EVALS="${REUSE_EXTERNAL_EVALS:-0}"

export EVAL_CORPUS="${EVAL_CORPUS:-/home/huoju/leask/runs/ii42-m160a-stage-d1-m150-subset-q500-eval-corpus-v1}"
export D0_EVAL_JSON="${D0_EVAL_JSON:-$STAGE2_ROOT/d0_full_corpus_eval_top1000/m110_full_corpus_index_eval.json}"
export D0_FOLLOWUP_JSON="${D0_FOLLOWUP_JSON:-$STAGE2_ROOT/d0_followup/m160_followup_geometry_probe.json}"
export FULL_EVAL_BM25_RANKINGS_CACHE="${FULL_EVAL_BM25_RANKINGS_CACHE:-$STAGE2_ROOT/d0_full_corpus_eval_top1000/m110_full_corpus_rankings.jsonl}"

export STAGE_D_ROOT="${STAGE_D_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d-v1}"
export STAGE_D1_SOURCE_ROOT="${STAGE_D1_SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d1-lowcost-v1}"
export STAGE_D1_INTERP_SOURCE_ROOT="${STAGE_D1_INTERP_SOURCE_ROOT:-$STAGE2_ROOT}"
export D10_INIT_CHECKPOINT="${D10_INIT_CHECKPOINT:-$STAGE2_ROOT/interpolations/d0_d7_a020/bm25sae_stageb_best.pt}"
export FRAGILE_QUERY_IDS="${FRAGILE_QUERY_IDS:-$STAGE2_ROOT/_taxonomy/stage_d_lost_good_taxonomy.json}"

export SWEEP_VARIANTS="${SWEEP_VARIANTS:-d9,d10,d11}"
export SWEEP_STEPS="${SWEEP_STEPS:-500,1000,1500,3000}"
export STAGE3_VARIANTS="${STAGE3_VARIANTS:-d9,d10,d11}"
export STAGE3_STEPS="${STAGE3_STEPS:-3000}"
export D10_STEPS="${D10_STEPS:-1500}"
export STAGE3_EVAL_EVERY="${STAGE3_EVAL_EVERY:-500}"
export STAGE3_SAVE_CHECKPOINT_STEPS="${STAGE3_SAVE_CHECKPOINT_STEPS:-500,1000,1500,3000}"
export D10_SAVE_CHECKPOINT_STEPS="${D10_SAVE_CHECKPOINT_STEPS:-500,1000,1500}"
export STAGE3_LR="${STAGE3_LR:-3.0e-5}"
export D10_LR="${D10_LR:-1.5e-5}"

export INTERP_TARGETS="${INTERP_TARGETS:-d7}"
export INTERP_ALPHAS="${INTERP_ALPHAS:-0.022,0.024,0.026,0.028,0.032,0.035}"
export STAGE3_RUN_INTERP="${STAGE3_RUN_INTERP:-0}"
export HELDOUT_BM25_RANKINGS_CACHE_ROOT="${HELDOUT_BM25_RANKINGS_CACHE_ROOT:-$STAGE2_ROOT/d0_heldout_top1000}"

exec /home/huoju/Work/II-42-dev/scripts/run_ii42_m160a_stage_d1_local.sh
