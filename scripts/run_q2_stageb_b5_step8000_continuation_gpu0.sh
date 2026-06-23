#!/usr/bin/env bash
set -Eeuo pipefail

# Q2 Stage-B B5 low-LR continuation on GPU0.
#
# Starts from the B2 step8000 checkpoint selected by M311/latent geometry, keeps
# the same H160 clean CE + B-m310 profile, and saves 500-step checkpoints for
# continuation/soup evaluation.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/Work/II-42-dev}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-${REMOTE_ROOT}/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"

B2_RUN="${B2_RUN:-ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-m310profile-b9000-v1}"
B2_INIT_CHECKPOINT="${B2_INIT_CHECKPOINT:-${RUNS_ROOT}/${B2_RUN}/bm25sae_stageb_step8000.pt}"

RUN_NAME="${RUN_NAME:-ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1}"
RUN_LABEL="${RUN_LABEL:-Q2 Stage-B B5 step8000 low-LR continuation}"

REMOTE_ROOT="${REMOTE_ROOT}" \
REPO_ROOT="${REPO_ROOT}" \
DIFFSAE_ROOT="${DIFFSAE_ROOT}" \
RUNS_ROOT="${RUNS_ROOT}" \
RUN_NAME="${RUN_NAME}" \
RUN_LABEL="${RUN_LABEL}" \
INIT_CHECKPOINT="${B2_INIT_CHECKPOINT}" \
TRAIN_STEPS="${TRAIN_STEPS:-3000}" \
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000,2500,3000}" \
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-250}" \
LR="${LR:-1.0e-6}" \
CHECKPOINT_STAGE="${CHECKPOINT_STAGE:-stage_b_clean_ce_q2_b5_continuation}" \
LINEAGE="${LINEAGE:-Q2 Stage-B B5 low-LR continuation from B2 step8000, H160 clean CE, B-m310 profile}" \
EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Q2-StageB-B5}" \
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q2-stageb-b5:h160-clean:b2-step8000-continuation:b-m310}" \
bash "${REPO_ROOT}/scripts/run_q2_stageb_b2_main_clean_ce_gpu0.sh"
