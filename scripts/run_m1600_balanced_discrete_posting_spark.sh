#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1600-balanced-discrete-v1}"
SOURCE_DIR="${SOURCE_DIR:-${RUN_ROOT}/source}"
RUN_NAME="${RUN_NAME:-m1600a-fiqa-balanced-source-seed1600}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/runs/${RUN_NAME}}"
CACHE_DIR="${CACHE_DIR:-${RUN_ROOT}/cache/bge-base-msmarco-v1}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv}"
DEFAULT_MODEL_PATH="/home/huoju/leask/hf_cache/hub/"
DEFAULT_MODEL_PATH+="models--BAAI--bge-base-en-v1.5/snapshots/"
DEFAULT_MODEL_PATH+="a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
MODEL_PATH="${MODEL_PATH:-${DEFAULT_MODEL_PATH}}"
TEACHER_ROOT="${TEACHER_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1/data/en-msmarco}"
EVAL_ROOT="${EVAL_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
HF_HOME="${HF_HOME:-/home/huoju/leask/hf_cache}"
CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}"

required=(
    "${SOURCE_DIR}/scripts/train_m1600_balanced_discrete_posting.py"
    "${SOURCE_DIR}/scripts/research_sae_m1540_latent_terms_reproduction.py"
    "${SOURCE_DIR}/scripts/audit_m1520_ursi_posting_surface.py"
    "${SOURCE_DIR}/scripts/build_m1520_ursi_codebook.py"
    "${MODEL_PATH}/config.json"
    "${TEACHER_ROOT}/train.jsonl"
    "${TEACHER_ROOT}/validation.jsonl"
    "${EVAL_ROOT}/fiqa/documents.jsonl"
    "${EVAL_ROOT}/fiqa/queries.jsonl"
    "${EVAL_ROOT}/fiqa/quality_qrels.json"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1600 input: %s\n' "${path}" >&2
        exit 66
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1600 container venv: %s\n' "${VENV}" >&2
    exit 66
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'refusing to overwrite M1600 output: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi
free_kb="$(df -Pk "$(dirname "${RUN_ROOT}")" | awk 'NR==2 {print $4}')"
if (( free_kb < 40 * 1024 * 1024 )); then
    printf 'M1600 requires at least 40 GiB free; found %s KiB\n' \
        "${free_kb}" >&2
    exit 75
fi

mkdir -p "${LOG_DIR}"
log_path="${LOG_DIR}/${RUN_NAME}.log"
eval_args=()
if [[ "${RUN_OFFICIAL:-1}" == "1" ]]; then
    eval_args=(
        --eval-data-root "${EVAL_ROOT}"
        --eval-reference-root "${EVAL_ROOT}"
        --eval-datasets "${EVAL_DATASETS:-fiqa}"
    )
fi
prepare_args=()
if [[ "${PREPARE_ONLY:-0}" == "1" ]]; then
    prepare_args=(--prepare-only)
fi
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    -e HF_HOME="${HF_HOME}" \
    -e TOKENIZERS_PARALLELISM=false \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE}" \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/train_m1600_balanced_discrete_posting.py \
        --model-path "${MODEL_PATH}" \
        --train-data "${TEACHER_ROOT}/train.jsonl" \
        --validation-data "${TEACHER_ROOT}/validation.jsonl" \
        --output-dir "${OUTPUT_DIR}" \
        --cache-dir "${CACHE_DIR}" \
        "${eval_args[@]}" \
        --seed "${SEED:-1600}" \
        --train-limit "${TRAIN_LIMIT:-10000}" \
        --validation-limit "${VALIDATION_LIMIT:-1000}" \
        --groups "${POSTING_GROUPS:-8}" \
        --keys-per-group "${KEYS_PER_GROUP:-128}" \
        --adapter-rank "${ADAPTER_RANK:-32}" \
        --kmeans-samples "${KMEANS_SAMPLES:-20000}" \
        --kmeans-steps "${KMEANS_STEPS:-8}" \
        --max-steps "${MAX_STEPS:-1000}" \
        --batch-size "${BATCH_SIZE:-4}" \
        --candidates "${CANDIDATES:-128}" \
        --teacher-top "${TEACHER_TOP:-96}" \
        --positive-top "${POSITIVE_TOP:-16}" \
        --balance-batch "${BALANCE_BATCH:-128}" \
        --learning-rate "${LEARNING_RATE:-0.0003}" \
        --eval-every "${EVAL_EVERY:-100}" \
        --checkpoint-query-groups "${CHECKPOINT_QUERY_GROUPS:-6}" \
        --checkpoint-query-probes "${CHECKPOINT_QUERY_PROBES:-1}" \
        --query-policies "${QUERY_POLICIES:-4x1,6x1,8x1,8x2}" \
        --clearml-project "${CLEARML_PROJECT:-II42/M1600}" \
        --clearml-task "${CLEARML_TASK:-${RUN_NAME}}" \
        "${prepare_args[@]}" \
    2>&1 | tee "${log_path}"

if [[ "${PREPARE_ONLY:-0}" != "1" ]]; then
    test -s "${OUTPUT_DIR}/checkpoint-initial.pt"
fi
test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
