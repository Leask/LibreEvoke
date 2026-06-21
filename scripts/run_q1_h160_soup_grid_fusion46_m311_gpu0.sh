#!/usr/bin/env bash
set -Eeuo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
SCRIPT_ROOT="${SCRIPT_ROOT:-${REMOTE_ROOT}/q1_train_scripts}"
LOG_DIR="${LOG_DIR:-${REMOTE_ROOT}/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_ROOT="${RUN_ROOT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-soup-grid-fusion46-v1}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${RUN_ROOT}/checkpoints}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/q1_h160_soup_grid_fusion46_m311_gpu0.log}"

BASE_CHECKPOINT="${BASE_CHECKPOINT:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-old_init-b9000-clean-ce-b24-v1/bm25sae_stageb_step7000.pt}"
CONT_RUN="${CONT_RUN:-${RUNS_ROOT}/ii42-rlt-sae-q1data-h160-clean-step7000-cont-lr2e6-b3000-clean-ce-b24-v1}"
CONT_STEP1500="${CONT_STEP1500:-${CONT_RUN}/bm25sae_stageb_step1500.pt}"
CONT_STEP2000="${CONT_STEP2000:-${CONT_RUN}/bm25sae_stageb_step2000.pt}"
CONT_STEP2500="${CONT_STEP2500:-${CONT_RUN}/bm25sae_stageb_step2500.pt}"

DATASETS="${DATASETS:-scifact nfcorpus fiqa}"
FORCE="${FORCE:-0}"
BM25_WEIGHT="${BM25_WEIGHT:-0.46}"
SAE_WEIGHT="${SAE_WEIGHT:-1.0}"

mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}"
exec > >(tee -a "${LOG_PATH}") 2>&1

echo "==== Q1 H160 soup grid fusion46 start $(date -Is) ===="
echo "run_root=${RUN_ROOT}"
echo "checkpoint_dir=${CHECKPOINT_DIR}"
echo "bm25_weight=${BM25_WEIGHT}"
echo "datasets=${DATASETS}"
echo "log_path=${LOG_PATH}"

for checkpoint in "${BASE_CHECKPOINT}" "${CONT_STEP1500}" "${CONT_STEP2000}" "${CONT_STEP2500}"; do
  if [[ ! -s "${checkpoint}" ]]; then
    echo "missing checkpoint: ${checkpoint}" >&2
    exit 1
  fi
done
if [[ ! -s "${SCRIPT_ROOT}/scripts/research_sae_q1_checkpoint_soup.py" ]]; then
  echo "missing soup script: ${SCRIPT_ROOT}/scripts/research_sae_q1_checkpoint_soup.py" >&2
  exit 1
fi
if [[ ! -x "${SCRIPT_ROOT}/run_q1_h160_fusion_weight_m311_gpu0.sh" ]]; then
  echo "missing fusion weight wrapper: ${SCRIPT_ROOT}/run_q1_h160_fusion_weight_m311_gpu0.sh" >&2
  exit 1
fi

echo "---- host GPU state ----"
nvidia-smi

make_soup() {
  local output_id="$1"
  shift
  local output_checkpoint="${CHECKPOINT_DIR}/soup-${output_id}.pt"
  local summary_json="${CHECKPOINT_DIR}/soup-${output_id}-summary.json"
  if [[ "${FORCE}" == "1" || ! -s "${output_checkpoint}" ]]; then
    echo "==== make soup ${output_id} start $(date -Is) ===="
    docker run --rm \
      --network none \
      -e CUDA_VISIBLE_DEVICES= \
      -e NVIDIA_VISIBLE_DEVICES=void \
      -e PYTHONPATH="${SCRIPT_ROOT}/scripts:${REMOTE_ROOT}/diffsae-codex/src" \
      -v "${REMOTE_ROOT}:${REMOTE_ROOT}" \
      -w "${SCRIPT_ROOT}" \
      "${IMAGE}" \
      python3 scripts/research_sae_q1_checkpoint_soup.py \
        --output-id "soup-${output_id}" \
        --output-checkpoint "${output_checkpoint}" \
        --summary-json "${summary_json}" \
        "$@"
    echo "==== make soup ${output_id} done $(date -Is) ===="
  else
    echo "reuse existing soup checkpoint: ${output_checkpoint}"
  fi

  echo "==== M311 soup ${output_id} bm25=${BM25_WEIGHT} start $(date -Is) ===="
  env \
    CHECKPOINT="${output_checkpoint}" \
    RUN_PREFIX="ii42-rlt-sae-q1data-h160-soup-grid-fusion46-${output_id}" \
    LOG_PATH="${LOG_DIR}/ii42-rlt-sae-q1data-h160-soup-grid-fusion46-${output_id}.log" \
    BM25_WEIGHTS="${BM25_WEIGHT}" \
    SAE_WEIGHT="${SAE_WEIGHT}" \
    DATASETS="${DATASETS}" \
    FORCE="${FORCE}" \
    "${SCRIPT_ROOT}/run_q1_h160_fusion_weight_m311_gpu0.sh"
  echo "==== M311 soup ${output_id} bm25=${BM25_WEIGHT} done $(date -Is) ===="
}

make_soup "b60-s1500w20-s2000w20" \
  --member "base_step7000:0.60:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.20:${CONT_STEP1500}" \
  --member "cont_step2000:0.20:${CONT_STEP2000}"

make_soup "b65-s1500w175-s2000w175" \
  --member "base_step7000:0.65:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.175:${CONT_STEP1500}" \
  --member "cont_step2000:0.175:${CONT_STEP2000}"

make_soup "b70-s1500w15-s2000w15" \
  --member "base_step7000:0.70:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.15:${CONT_STEP1500}" \
  --member "cont_step2000:0.15:${CONT_STEP2000}"

make_soup "b60-s1500w15-s2000w15-s2500w10" \
  --member "base_step7000:0.60:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.15:${CONT_STEP1500}" \
  --member "cont_step2000:0.15:${CONT_STEP2000}" \
  --member "cont_step2500:0.10:${CONT_STEP2500}"

make_soup "b625-s1500w15-s2000w15-s2500w075" \
  --member "base_step7000:0.625:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.15:${CONT_STEP1500}" \
  --member "cont_step2000:0.15:${CONT_STEP2000}" \
  --member "cont_step2500:0.075:${CONT_STEP2500}"

make_soup "b65-s1500w15-s2000w15-s2500w05" \
  --member "base_step7000:0.65:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.15:${CONT_STEP1500}" \
  --member "cont_step2000:0.15:${CONT_STEP2000}" \
  --member "cont_step2500:0.05:${CONT_STEP2500}"

make_soup "b70-s1500w10-s2000w10-s2500w10" \
  --member "base_step7000:0.70:${BASE_CHECKPOINT}" \
  --member "cont_step1500:0.10:${CONT_STEP1500}" \
  --member "cont_step2000:0.10:${CONT_STEP2000}" \
  --member "cont_step2500:0.10:${CONT_STEP2500}"

make_soup "b75-s2500w25" \
  --member "base_step7000:0.75:${BASE_CHECKPOINT}" \
  --member "cont_step2500:0.25:${CONT_STEP2500}"

echo "==== Q1 H160 soup grid fusion46 done $(date -Is) ===="
