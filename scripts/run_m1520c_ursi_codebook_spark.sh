#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m1520-ursi-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
PYTHON="${PYTHON:-/home/huoju/leask/runs/ii42-m1513-ssr-grouped-canary-v1/venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a}"
CORPUS="${CORPUS:-/home/huoju/leask/data/psql_bm25s_sae_beir15_shared/msmarco/documents.jsonl}"
OUTPUT="${OUTPUT:-${RUN_DIR}/m1520c/codebook-32k.pt}"
LOG="${LOG:-${RUN_DIR}/m1520c/fit.log}"
EXIT_STATUS="${EXIT_STATUS:-${RUN_DIR}/m1520c/fit.exit}"

mkdir -p "$(dirname "${OUTPUT}")"
if [[ -e "${OUTPUT}" || -e "${LOG}" || -e "${EXIT_STATUS}" ]]; then
    echo 'Refusing to overwrite an existing M1520C artifact.' >&2
    exit 2
fi

set +e
docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -e HF_HOME=/home/huoju/leask/hf_cache \
    "${IMAGE}" \
    "${PYTHON}" \
    "${RUN_DIR}/src/build_m1520_ursi_codebook.py" fit \
    --model-path "${MODEL_PATH}" \
    --corpus "${CORPUS}" \
    --output "${OUTPUT}" \
    --device cuda \
    --max-documents "${MAX_DOCUMENTS:-4096}" \
    --max-tokens "${MAX_TOKENS:-262144}" \
    --max-length "${MAX_LENGTH:-256}" \
    --batch-size "${BATCH_SIZE:-16}" \
    --background-components "${BACKGROUND_COMPONENTS:-8}" \
    --background-quantile "${BACKGROUND_QUANTILE:-0.20}" \
    --lexical-background-df "${LEXICAL_BACKGROUND_DF:-0.20}" \
    --coarse-clusters "${COARSE_CLUSTERS:-256}" \
    --fine-clusters "${FINE_CLUSTERS:-128}" \
    --coarse-iterations "${COARSE_ITERATIONS:-15}" \
    --fine-iterations "${FINE_ITERATIONS:-8}" \
    --assignment-chunk "${ASSIGNMENT_CHUNK:-8192}" \
    --seed "${SEED:-1520}" 2>&1 | tee "${LOG}"
status="${PIPESTATUS[0]}"
set -e
printf '%s\n' "${status}" > "${EXIT_STATUS}"
exit "${status}"
