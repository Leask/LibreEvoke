#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1800-token-routed-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1812a-citadel-full-corpus-beir-seed1812}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
CITADEL_ROOT="${CITADEL_ROOT:-${RUN_ROOT}/external-models/citadel}"
CACHE_DIR="${CACHE_DIR:-${CITADEL_ROOT}/beir-cache-v1}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
CHECKPOINT="${CHECKPOINT:-${CITADEL_ROOT}/checkpoint_best.ckpt}"
PYTHON_TARGET="${PYTHON_TARGET:-${CITADEL_ROOT}/python}"
HF_HOME="${HF_HOME:-${CITADEL_ROOT}/huggingface}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"

required=(
    "${SOURCE_DIR}/scripts/evaluate_m1812_citadel_full_corpus_beir.py"
    "${SOURCE_DIR}/scripts/audit_m1811_citadel_learned_routing.py"
    "${CHECKPOINT}"
    "${PYTHON_TARGET}/omegaconf/__init__.py"
)
for dataset in scifact nfcorpus; do
    required+=(
        "${DATA_ROOT}/${dataset}/documents.jsonl"
        "${DATA_ROOT}/${dataset}/queries.jsonl"
        "${DATA_ROOT}/${dataset}/quality_qrels.json"
    )
done
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1812 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1812 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}" "${HF_HOME}" "${CACHE_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -e "HF_HOME=${HF_HOME}" \
    -e "PYTHONPATH=${PYTHON_TARGET}:${SOURCE_DIR}/scripts" \
    -w "${SOURCE_DIR}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/evaluate_m1812_citadel_full_corpus_beir.py \
        --checkpoint "${CHECKPOINT}" \
        --data-root "${DATA_ROOT}" \
        --cache-dir "${CACHE_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --datasets "${DATASETS:-scifact,nfcorpus}" \
        --seed "${SEED:-1812}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
