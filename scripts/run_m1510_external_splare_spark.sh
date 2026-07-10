#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/huoju/leask/dev/ii42-m327-work}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1510-external-sparse-v1}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
HF_HOME="${HF_HOME:-${RUN_ROOT}/hf}"
ADAPTER_PATH="${ADAPTER_PATH:-${RUN_ROOT}/external/splare-demo/artifacts_v3}"
VENV="${VENV:-${RUN_ROOT}/venv}"
DATASETS="${DATASETS:-nfcorpus scifact fiqa}"
DATASETS="${DATASETS//,/ }"
MODE="${MODE:-all}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_DOCS="${MAX_DOCS:-0}"
MAX_QUERIES="${MAX_QUERIES:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${RUN_ROOT}/results}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

SAE_PATH="${SAE_PATH:-}"
if [[ -z "${SAE_PATH}" ]]; then
    SAE_PATH="$(find "${HF_HOME}/hub/models--google--gemma-scope-2b-pt-res" \
        -path '*/layer_18/width_65k/average_l0_116/params.npz' \
        -print -quit)"
fi
if [[ -z "${SAE_PATH}" || ! -f "${SAE_PATH}" ]]; then
    echo 'missing Gemma Scope SAE params.npz' >&2
    exit 2
fi

BASELINE_MATRIX="${BASELINE_MATRIX:-${RUN_ROOT}/baselines/m603_official_beir15_native_12.json}"

exec docker run --rm --gpus all --ipc host \
    -e HOME=/home/huoju \
    -e HF_HOME="${HF_HOME}" \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -v /home/huoju:/home/huoju \
    -w "${REPO_ROOT}" \
    "${IMAGE}" \
    "${VENV}/bin/python" scripts/evaluate_m1510_external_splare.py \
        --data-root "${DATA_ROOT}" \
        --output-root "${OUTPUT_ROOT}" \
        --datasets ${DATASETS} \
        --backbone google/gemma-2-2b \
        --adapter-path "${ADAPTER_PATH}" \
        --tokenizer-path "${ADAPTER_PATH}" \
        --sae-path "${SAE_PATH}" \
        --baseline-matrix "${BASELINE_MATRIX}" \
        --device cuda \
        --batch-size "${BATCH_SIZE}" \
        --max-docs "${MAX_DOCS}" \
        --max-queries "${MAX_QUERIES}" \
        --mode "${MODE}"
