#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1723-joint-residual-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
M1600_ROOT="${M1600_ROOT:-/home/huoju/leask/runs/ii42-m1600-balanced-discrete-v1}"
M1722_ROOT="${M1722_ROOT:-/home/huoju/leask/runs/ii42-m1722-residual-native-v1}"
TEACHER_ROOT="${TEACHER_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco}"
SURFACE="${SURFACE:-canary}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

if [[ "${SURFACE}" == "canary" ]]; then
    CACHE_DIR="${CACHE_DIR:-${M1600_ROOT}/cache/bge-msmarco4k-v1}"
    CODEBOOK_RUN="${CODEBOOK_RUN:-m1600a-s1b-multicode-capacity-seed1601}"
    BM25_CACHE_DIR="${BM25_CACHE_DIR:-${M1722_ROOT}/cache/bm25-canary-v1}"
    RUN_NAME="${RUN_NAME:-m1723a-joint-residual-source4k-seed1723-v1}"
    MAX_STEPS="${MAX_STEPS:-2000}"
elif [[ "${SURFACE}" == "full" ]]; then
    CACHE_DIR="${CACHE_DIR:-${M1600_ROOT}/cache/bge-msmarco10k-v1}"
    CODEBOOK_RUN="${CODEBOOK_RUN:-m1600a-s2b-multicode-capacity10k-seed1601}"
    BM25_CACHE_DIR="${BM25_CACHE_DIR:-${M1722_ROOT}/cache/bm25-full-v1}"
    RUN_NAME="${RUN_NAME:-m1723b-joint-residual-source10k-seed1723-v1}"
    MAX_STEPS="${MAX_STEPS:-4000}"
else
    printf 'unsupported M1723 surface: %s\n' "${SURFACE}" >&2
    exit 64
fi

CODEBOOK_CHECKPOINT="${CODEBOOK_CHECKPOINT:-${M1600_ROOT}/runs/${CODEBOOK_RUN}/codebook-initial.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
required=(
    "${SOURCE_DIR}/scripts/train_m1723_joint_residual_source.py"
    "${SOURCE_DIR}/scripts/train_m1722_residual_native_router.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_discrete_posting.py"
    "${SOURCE_DIR}/scripts/train_m1600_balanced_query_router.py"
    "${SOURCE_DIR}/scripts/research_sae_m393_mteb_tail_bm25_eval.py"
    "${CACHE_DIR}/train.npz"
    "${CACHE_DIR}/validation.npz"
    "${CODEBOOK_CHECKPOINT}"
    "${TEACHER_ROOT}/train.jsonl"
    "${TEACHER_ROOT}/validation.jsonl"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1723 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1723 container venv: %s\n' "${VENV}" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1723 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/train_m1723_joint_residual_source.py \
        --train-cache "${CACHE_DIR}/train.npz" \
        --validation-cache "${CACHE_DIR}/validation.npz" \
        --train-text-data "${TEACHER_ROOT}/train.jsonl" \
        --validation-text-data "${TEACHER_ROOT}/validation.jsonl" \
        --codebook-checkpoint "${CODEBOOK_CHECKPOINT}" \
        --bm25-cache-dir "${BM25_CACHE_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --seed "${SEED:-1723}" \
        --max-steps "${MAX_STEPS}" \
        --batch-size "${BATCH_SIZE:-16}" \
        --candidates "${CANDIDATES:-128}" \
        --teacher-documents "${TEACHER_DOCUMENTS:-96}" \
        --query-probes "${QUERY_PROBES:-8}" \
        --learning-rate "${LEARNING_RATE:-0.0001}" \
        --lambda-query-cost "${LAMBDA_QUERY_COST:-0.0}" \
        --query-read-target "${QUERY_READ_TARGET:-0.18}" \
        --df-refresh-steps "${DF_REFRESH_STEPS:-50}" \
        --df-batch-size "${DF_BATCH_SIZE:-2048}" \
        $(if [[ "${CORPUS_DF_COST:-0}" == "1" ]]; then
            printf -- '--corpus-df-cost'
        fi) \
        $(if [[ "${EVAL_TRAIN_COST:-0}" == "1" ]]; then
            printf -- '--eval-train-cost'
        fi) \
        --eval-every "${EVAL_EVERY:-100}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1723}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
    2>&1 | tee "${log_path}"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
