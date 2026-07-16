#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1970-compact-dense-cascade-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
DATASET="${DATASET:-fiqa}"
INPUT_DIR="${INPUT_DIR:-${RUN_ROOT}/inputs/${DATASET}}"
DENSE_ROOT="${DENSE_ROOT:-/home/huoju/leask/runs/m150-beir-full-pplx/${DATASET}}"
OFFICIAL_ROOT="${OFFICIAL_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1/${DATASET}}"
DENSE_QUERIES="${DENSE_QUERIES:-${OFFICIAL_ROOT}/queries.jsonl}"
QRELS="${QRELS:-${OFFICIAL_ROOT}/quality_qrels.json}"
BM25_CACHE="${BM25_CACHE:-${RUN_ROOT}/cache/${DATASET}-m1960-docs-bm25.pkl}"
RUN_NAME="${RUN_NAME:-m1970a-${DATASET}-compact-dense-cascade-oracle-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"
PROJECTION_BASIS="${PROJECTION_BASIS:-}"
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

required=(
    "${SOURCE_DIR}/scripts/research_sae_m1970_compact_dense_cascade_oracle.py"
    "${DENSE_ROOT}/documents.jsonl"
    "${DENSE_QUERIES}"
    "${QRELS}"
    "${INPUT_DIR}/${DATASET}.sae.documents.npz"
    "${INPUT_DIR}/${DATASET}.sae.queries.npz"
    "${INPUT_DIR}/${DATASET}.document_ids.txt"
    "${INPUT_DIR}/${DATASET}.query_ids.txt"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1970 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ -n "${VENV}" ]]; then
    if [[ ! -x "${VENV}/bin/python" ]]; then
        printf 'missing M1970 container venv: %s\n' "${VENV}" >&2
        exit 66
    fi
    PYTHON_BIN="${VENV}/bin/python"
fi
projection_args=()
if [[ -n "${PROJECTION_BASIS}" ]]; then
    if [[ ! -s "${PROJECTION_BASIS}" ]]; then
        printf 'missing M1970 projection basis: %s\n' \
            "${PROJECTION_BASIS}" >&2
        exit 66
    fi
    projection_args=(--projection-basis "${PROJECTION_BASIS}")
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1970 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}" "$(dirname "${BM25_CACHE}")"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --user "${HOST_UID}:${HOST_GID}" \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    -e HOME=/home/huoju/leask \
    -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
    -e OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" \
    "${IMAGE}" \
    "${PYTHON_BIN}" \
        scripts/research_sae_m1970_compact_dense_cascade_oracle.py \
        --dataset "${DATASET}" \
        --dense-documents "${DENSE_ROOT}/documents.jsonl" \
        --dense-queries "${DENSE_QUERIES}" \
        --bm25-cache "${BM25_CACHE}" \
        --qrels "${QRELS}" \
        --m190-documents "${INPUT_DIR}/${DATASET}.sae.documents.npz" \
        --m190-queries "${INPUT_DIR}/${DATASET}.sae.queries.npz" \
        --m190-document-ids "${INPUT_DIR}/${DATASET}.document_ids.txt" \
        --m190-query-ids "${INPUT_DIR}/${DATASET}.query_ids.txt" \
        --output-dir "${OUTPUT_DIR}" \
        --dimensions "${DIMENSIONS:-32,64,96,128,192,256}" \
        --candidate-depths "${CANDIDATE_DEPTHS:-256,1000}" \
        --quantization "${QUANTIZATION:-float32,float16,int8_row}" \
        "${projection_args[@]}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1970}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
