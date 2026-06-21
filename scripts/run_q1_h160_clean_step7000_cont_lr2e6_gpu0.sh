#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"

H160_ROOT="${H160_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1-data-mined-hard-v1/embedded_candidate_roots_h160_clean}"
TRAIN_ROOT="${TRAIN_ROOT:-${H160_ROOT}/q1_train_pplx_candidate_root_h160_clean}"
EVAL_ROOT="${EVAL_ROOT:-${H160_ROOT}/q1_gate_dev_pplx_candidate_root_h160_clean}"

BASE_RUN="${BASE_RUN:-ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${RUNS_ROOT}/${BASE_RUN}/bm25sae_stageb_step7000.pt}"

RUN_PREFIX="${RUN_PREFIX:-ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6}"
RUN_SUFFIX="${RUN_SUFFIX:-clean-ce-b24-v1}"
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL:-q1-data-mined-hard-v1:pplx:candidate160-clean:step7000-cont-lr2e6}"
LINEAGE_SUFFIX="${LINEAGE_SUFFIX:-clean CE + H160 clean root + step7000 continuation lr2e-6}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_h160_clean_step7000_cont_lr2e6_b3000_gpu0.log}"

CANDIDATE_K="${CANDIDATE_K:-160}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
TRAIN_STEPS="${TRAIN_STEPS:-3000}"
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY:-500}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-500,1000,1500,2000,2500,3000}"
LR="${LR:-2.0e-6}"
INDEXED_DOC_BANK="${INDEXED_DOC_BANK:-1}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 H160 clean step7000 continuation start $(date -Is) ===="
echo "host=$(hostname) user=$(whoami) pid=$$"
echo "train_root=${TRAIN_ROOT}"
echo "eval_root=${EVAL_ROOT}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "run_prefix=${RUN_PREFIX}"
echo "run_suffix=${RUN_SUFFIX}"
echo "candidate_k=${CANDIDATE_K}"
echo "train_batch_size=${TRAIN_BATCH_SIZE}"
echo "train_steps=${TRAIN_STEPS}"
echo "train_eval_every=${TRAIN_EVAL_EVERY}"
echo "train_save_steps=${TRAIN_SAVE_STEPS}"
echo "lr=${LR}"
echo "indexed_doc_bank=${INDEXED_DOC_BANK}"
echo "log_path=${LOG_PATH}"

if [[ "${CANDIDATE_K}" != "160" ]]; then
  echo "this wrapper is for candidate_k=160; got ${CANDIDATE_K}" >&2
  exit 2
fi

for path in \
  "${TRAIN_ROOT}/candidate_rows.jsonl" \
  "${TRAIN_ROOT}/documents.jsonl" \
  "${TRAIN_ROOT}/queries.jsonl" \
  "${EVAL_ROOT}/candidate_rows.jsonl" \
  "${EVAL_ROOT}/documents.jsonl" \
  "${EVAL_ROOT}/queries.jsonl" \
  "${INIT_CHECKPOINT}" \
  "${SCRIPT_ROOT}/q1_stageb_d1_gpu0.sh"
do
  if [[ ! -s "${path}" ]]; then
    echo "missing input: ${path}" >&2
    exit 1
  fi
done

cd "${SCRIPT_ROOT}"

MODE=train \
TRAIN_ROOT="${TRAIN_ROOT}" \
EVAL_ROOT="${EVAL_ROOT}" \
INIT_LABEL=step7000_cont \
INIT_CHECKPOINT="${INIT_CHECKPOINT}" \
RUN_PREFIX="${RUN_PREFIX}" \
RUN_SUFFIX="${RUN_SUFFIX}" \
STAGE_B_ROWS_LABEL="${STAGE_B_ROWS_LABEL}" \
LINEAGE_SUFFIX="${LINEAGE_SUFFIX}" \
CANDIDATE_K=160 \
INDEXED_DOC_BANK="${INDEXED_DOC_BANK}" \
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
TRAIN_STEPS="${TRAIN_STEPS}" \
TRAIN_EVAL_EVERY="${TRAIN_EVAL_EVERY}" \
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS}" \
LR="${LR}" \
./q1_stageb_d1_gpu0.sh

echo "==== Q1 H160 clean step7000 continuation done $(date -Is) ===="
