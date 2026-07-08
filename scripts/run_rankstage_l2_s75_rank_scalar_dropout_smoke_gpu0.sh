#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"

S66_MIX_ROOT="${S66_MIX_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix}"
VPACK_ROOT="${VPACK_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-vpack-v0-v6_20260708T1650Z/candidate_roots}"
Q1_PACKAGE_ROOT="${Q1_PACKAGE_ROOT:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z}"
Q1_VALIDATION_ROOT="${Q1_VALIDATION_ROOT:-${Q1_PACKAGE_ROOT}/validation/candidate_roots/q1_pplx_gate_dev}"
Q1_TEST_ROOT="${Q1_TEST_ROOT:-${Q1_PACKAGE_ROOT}/test/candidate_roots/q1_pplx_gate_dev}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s75-rank-scalar-dropout-infra-smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s75_rank_scalar_dropout_infra_smoke_${RUN_NAME}}"

env \
  VARIANT=s75a \
  RUN_NAME="${RUN_NAME}" \
  SESSION_NAME="${SESSION_NAME}" \
  TRAIN_ROOT="${TRAIN_ROOT:-${S66_MIX_ROOT}}" \
  TRAIN_STEPS="${TRAIN_STEPS:-3}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}" \
  EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}" \
  MAX_TRAIN_ROWS="${MAX_TRAIN_ROWS:-512}" \
  MAX_EVAL_ROWS="${MAX_EVAL_ROWS:-256}" \
  EVAL_EVERY="${EVAL_EVERY:-1}" \
  SAVE_STEPS="${SAVE_STEPS:-1,2,3}" \
  SKIP_TEST_ROOTS="${SKIP_TEST_ROOTS:-1}" \
  SELECTION_EVAL_ROOTS="${SELECTION_EVAL_ROOTS:-${VPACK_ROOT}/V5_domain_transfer_qrel ${VPACK_ROOT}/V6_strict_ood_qrel ${Q1_VALIDATION_ROOT} ${Q1_TEST_ROOT}}" \
  ROLLBACK_ON_SELECTION_REGRESSION="${ROLLBACK_ON_SELECTION_REGRESSION:-1}" \
  SCALAR_DROPOUT="${SCALAR_DROPOUT:-rank}" \
  SCALAR_DROPOUT_PROB="${SCALAR_DROPOUT_PROB:-0.80}" \
  scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
