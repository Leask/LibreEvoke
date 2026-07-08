#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"

S66_MIX_ROOT="${S66_MIX_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s66-semantic-mix-full_20260708T184604Z/candidate_roots/semantic_train_mix}"
VPACK_ROOT="${VPACK_ROOT:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-vpack-v0-v6_20260708T1650Z/candidate_roots}"
Q1_PACKAGE_ROOT="${Q1_PACKAGE_ROOT:-${RUNS_ROOT}/rankstage-l-ood-q1-v1/qwen4_base_a0p5_q1_gate_dev_ood_gated_package_20260705T140832Z}"
Q1_VALIDATION_ROOT="${Q1_VALIDATION_ROOT:-${Q1_PACKAGE_ROOT}/validation/candidate_roots/q1_pplx_gate_dev}"
Q1_TEST_ROOT="${Q1_TEST_ROOT:-${Q1_PACKAGE_ROOT}/test/candidate_roots/q1_pplx_gate_dev}"
S70_SUMMARY="${S70_SUMMARY:-${RUNS_ROOT}/rankstage-l2-rootcause-ood-v2/ii42-rankstage-l2-s70b-atom-shortcut-audit-mr512-fullselect_20260708T211500Z/atom_shortcut_summary.json}"

RUN_NAME="${RUN_NAME:-ii42-rankstage-l2-s71a-atom-dropout-union-s65select-rollback-mtr4000-step100_$(date -u +%Y%m%dT%H%M%SZ)}"
SESSION_NAME="${SESSION_NAME:-rankstage_l2_s71a_atom_dropout_union_s65select_rollback_mtr4000_step100_${RUN_NAME}}"

env \
  VARIANT=s71a \
  RUN_NAME="${RUN_NAME}" \
  SESSION_NAME="${SESSION_NAME}" \
  TRAIN_ROOT="${TRAIN_ROOT:-${S66_MIX_ROOT}}" \
  TRAIN_STEPS="${TRAIN_STEPS:-100}" \
  TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}" \
  EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-256}" \
  MAX_TRAIN_ROWS="${MAX_TRAIN_ROWS:-4000}" \
  MAX_EVAL_ROWS="${MAX_EVAL_ROWS:-128}" \
  EVAL_EVERY="${EVAL_EVERY:-20}" \
  SAVE_STEPS="${SAVE_STEPS:-20,40,60,80,100}" \
  SKIP_TEST_ROOTS="${SKIP_TEST_ROOTS:-1}" \
  SELECTION_EVAL_ROOTS="${SELECTION_EVAL_ROOTS:-${VPACK_ROOT}/V5_domain_transfer_qrel ${VPACK_ROOT}/V6_strict_ood_qrel ${Q1_VALIDATION_ROOT} ${Q1_TEST_ROOT}}" \
  ROLLBACK_ON_SELECTION_REGRESSION="${ROLLBACK_ON_SELECTION_REGRESSION:-1}" \
  ATOM_DROPOUT_SUMMARY="${ATOM_DROPOUT_SUMMARY:-${S70_SUMMARY}}" \
  ATOM_DROPOUT_MASK_SET="${ATOM_DROPOUT_MASK_SET:-union_mi}" \
  ATOM_DROPOUT_PROB="${ATOM_DROPOUT_PROB:-0.10}" \
  ATOM_DROPOUT_SCOPE="${ATOM_DROPOUT_SCOPE:-both}" \
  ATOM_DROPOUT_GRANULARITY="${ATOM_DROPOUT_GRANULARITY:-atom}" \
  ATOM_DROPOUT_ACTIONS="${ATOM_DROPOUT_ACTIONS:-preserve,unknown}" \
  ATOM_DROPOUT_POSITIVE_POSITIONS="${ATOM_DROPOUT_POSITIVE_POSITIONS:-positive@0}" \
  ATOM_DROPOUT_SKIP_POSITIVE_POSITIONS="${ATOM_DROPOUT_SKIP_POSITIVE_POSITIONS:-positive@1-4,positive@10-19}" \
  scripts/run_rankstage_l2_s63_s64_pilot_gpu.sh
