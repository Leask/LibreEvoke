#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1910-latent-terms-native-bmp-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1910a-m1540-fiqa-full-surface-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a}"
CHECKPOINT="${CHECKPOINT:-/home/huoju/leask/runs/ii42-m1540-latent-terms-v1/runs/m1540a-paper-shape-262k-v1/m1540a_sae.pt}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"

required=(
    "${SOURCE_DIR}/scripts/prepare_m1910_latent_terms_bmp_surface.py"
    "${SOURCE_DIR}/scripts/research_sae_m1540_latent_terms_reproduction.py"
    "${MODEL_PATH}/config.json"
    "${CHECKPOINT}"
    "${DATA_ROOT}/fiqa/documents.input.jsonl"
    "${DATA_ROOT}/fiqa/queries.input.jsonl"
    "${DATA_ROOT}/fiqa/quality_qrels.json"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1910 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1910 container venv: %s\n' "${VENV}" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1910 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    -e TOKENIZERS_PARALLELISM=false \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/prepare_m1910_latent_terms_bmp_surface.py \
        --model-path "${MODEL_PATH}" \
        --checkpoint "${CHECKPOINT}" \
        --data-root "${DATA_ROOT}" \
        --output-dir "${OUTPUT_DIR}" \
        --hidden-batch-size "${HIDDEN_BATCH_SIZE:-16}" \
        --token-batch-size "${TOKEN_BATCH_SIZE:-512}" \
        --progress-every "${PROGRESS_EVERY:-1000}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/full/fiqa.documents.npz"
test -s "${OUTPUT_DIR}/full/fiqa.queries.npz"
test -s "${OUTPUT_DIR}/prune1/fiqa.documents.npz"
