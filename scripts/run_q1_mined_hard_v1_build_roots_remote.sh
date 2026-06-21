#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
Q1_ROOT="${Q1_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-v1/embedded_candidate_roots}"
RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1}"
OFFICIAL_ROOT="${OFFICIAL_ROOT:-${RUNS_ROOT}/ii42-m310b-official-roots-v1}"
D1_RANKINGS_ROOT="${D1_RANKINGS_ROOT:-${RUN_ROOT}/replay_rankings/d1_b9000_top200_fullcorpus}"
OLD_RANKINGS_ROOT="${OLD_RANKINGS_ROOT:-${RUN_ROOT}/replay_rankings/old_m329_top200_fullcorpus}"

TRAIN_BASE_ROOT="${TRAIN_BASE_ROOT:-${Q1_ROOT}/q1_train_pplx_candidate_root}"
GATE_BASE_ROOT="${GATE_BASE_ROOT:-${Q1_ROOT}/q1_gate_dev_pplx_candidate_root}"
HELDOUT_ROOT="${HELDOUT_ROOT:-${Q1_ROOT}/q1_heldout_pplx_candidate_root}"
TRAIN_OUTPUT_ROOT="${TRAIN_OUTPUT_ROOT:-${RUN_ROOT}/embedded_candidate_roots/q1_train_pplx_candidate_root_mined_h80}"
GATE_OUTPUT_ROOT="${GATE_OUTPUT_ROOT:-${RUN_ROOT}/embedded_candidate_roots/q1_gate_dev_pplx_candidate_root_mined_h80}"

BUILDER="${SCRIPT_ROOT}/scripts/build_q1_mined_hard_v1.py"

echo "==== Q1 mined-hard H80 root build start $(date -Is) ===="
echo "TRAIN_OUTPUT_ROOT=${TRAIN_OUTPUT_ROOT}"
echo "GATE_OUTPUT_ROOT=${GATE_OUTPUT_ROOT}"
echo "D1_RANKINGS_ROOT=${D1_RANKINGS_ROOT}"
echo "OLD_RANKINGS_ROOT=${OLD_RANKINGS_ROOT}"

python3 "${BUILDER}" build-mined-root \
  --base-root "${TRAIN_BASE_ROOT}" \
  --output-root "${TRAIN_OUTPUT_ROOT}" \
  --rankings-root "${D1_RANKINGS_ROOT}" \
  --rankings-split train \
  --old-rankings-root "${OLD_RANKINGS_ROOT}" \
  --heldout-root "${HELDOUT_ROOT}" \
  --extra-document-root-base "${OFFICIAL_ROOT}" \
  --leakage-role train \
  --output-split train \
  --candidate-k 80 \
  --source-top-k 200

python3 "${BUILDER}" build-mined-root \
  --base-root "${GATE_BASE_ROOT}" \
  --output-root "${GATE_OUTPUT_ROOT}" \
  --rankings-root "${D1_RANKINGS_ROOT}" \
  --rankings-split gate_dev \
  --old-rankings-root "${OLD_RANKINGS_ROOT}" \
  --heldout-root "${HELDOUT_ROOT}" \
  --extra-document-root-base "${OFFICIAL_ROOT}" \
  --leakage-role gate_dev \
  --output-split validation \
  --candidate-k 80 \
  --source-top-k 200

echo "==== train manifest ===="
cat "${TRAIN_OUTPUT_ROOT}/q1_mined_hard_v1_manifest.json"
echo "==== gate manifest ===="
cat "${GATE_OUTPUT_ROOT}/q1_mined_hard_v1_manifest.json"
echo "==== Q1 mined-hard H80 root build done $(date -Is) ===="
