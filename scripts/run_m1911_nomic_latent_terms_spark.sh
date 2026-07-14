#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
SOURCE_DIR="${SOURCE_DIR:-${BASE}/source}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
VENV="${VENV:-${BASE}/venv}"
HF_CACHE="${HF_CACHE:-${BASE}/hf_cache}"
CORPUS="${CORPUS:-${BASE}/data/fineweb-edu-10M/data/train-00000-of-00001.parquet}"
ACTIVATION_ROOT="${ACTIVATION_ROOT:-${BASE}/runs/m1911a-nomic-activation-cache-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-${BASE}/runs/m1911b-nomic-topk-sae-v1}"
LOCK_DIR="${LOCK_DIR:-${BASE}/locks}"

mkdir -p "${LOCK_DIR}"
exec 9>"${LOCK_DIR}/m1911-nomic-latent-terms.lock"
if ! flock -n 9; then
    printf 'another M1911 runner owns the experiment lock\n' >&2
    exit 75
fi

for path in \
    "${SOURCE_DIR}/scripts/prepare_m1911_nomic_activation_cache.py" \
    "${SOURCE_DIR}/scripts/train_m1911_latent_terms_sae.py" \
    "${CORPUS}"
do
    if [[ ! -e "${path}" ]]; then
        printf 'missing M1911 input: %s\n' "${path}" >&2
        exit 1
    fi
done
if [[ ! -L "${VENV}/bin/python" && ! -x "${VENV}/bin/python" ]]; then
    printf 'missing M1911 container Python: %s\n' "${VENV}/bin/python" >&2
    exit 1
fi

MODEL_SNAPSHOT="${HF_CACHE}/models--nomic-ai--nomic-embed-text-v1.5/snapshots/e9b6763023c676ca8431644204f50c2b100d9aab"
CODE_SNAPSHOT="${HF_CACHE}/models--nomic-ai--nomic-bert-2048/snapshots/7710840340a098cfb869c4f65e87cf2b1b70caca"
for path in "${MODEL_SNAPSHOT}" "${CODE_SNAPSHOT}"
do
    if [[ ! -d "${path}" ]]; then
        printf 'missing pinned M1911 Hugging Face snapshot: %s\n' "${path}" >&2
        exit 1
    fi
done

smoke_args=()
if [[ "${M1911_SMOKE:-0}" == "1" ]]; then
    smoke_args+=(--smoke)
fi

if [[ ! -f "${ACTIVATION_ROOT}/metadata.json" ]]; then
    docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${SOURCE_DIR}" \
        "${IMAGE}" \
        "${VENV}/bin/python" \
        scripts/prepare_m1911_nomic_activation_cache.py \
        --corpus-path "${CORPUS}" \
        --hf-cache "${HF_CACHE}" \
        --output-dir "${ACTIVATION_ROOT}" \
        "${smoke_args[@]}"
fi

docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    -e CLEARML_CONFIG_FILE=/home/huoju/leask/clearml.conf \
    -e CLEARML_API_HOST=http://100.116.110.26:8008 \
    -e CLEARML_WEB_HOST=http://100.116.110.26:8080 \
    -e CLEARML_FILES_HOST=http://100.116.110.26:8081 \
    "${IMAGE}" \
    "${VENV}/bin/python" \
    scripts/train_m1911_latent_terms_sae.py \
    --activation-root "${ACTIVATION_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --resume \
    "${smoke_args[@]}"
