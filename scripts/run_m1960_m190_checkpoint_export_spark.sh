#!/usr/bin/env bash
set -euo pipefail

DATASET="${DATASET:-nfcorpus}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
SOURCE_ROOT="${SOURCE_ROOT:-${RUN_ROOT}/source}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
CHECKPOINT="${CHECKPOINT:-/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
DOCUMENT_BATCH_SIZE="${DOCUMENT_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-512}"
REUSE="${REUSE:-0}"

if [[ ! -f "${SOURCE_ROOT}/scripts/export_m1960_m190_checkpoint_surface.py" ]]; then
    echo "missing M1960 exporter under ${SOURCE_ROOT}" >&2
    exit 1
fi
if [[ ! -f "${DATA_ROOT}/${DATASET}/documents.jsonl" ]]; then
    echo "missing dataset root: ${DATA_ROOT}/${DATASET}" >&2
    exit 1
fi
if [[ ! -f "${CHECKPOINT}" ]]; then
    echo "missing checkpoint: ${CHECKPOINT}" >&2
    exit 1
fi
if [[ ! -d "${DIFFSAE_ROOT}/src/diffsae" ]]; then
    echo "missing diffsae source: ${DIFFSAE_ROOT}" >&2
    exit 1
fi

mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/surfaces"

EXTRA_ARGS=()
if [[ "${REUSE}" == "1" ]]; then
    EXTRA_ARGS+=(--reuse)
elif [[ "${REUSE}" != "0" ]]; then
    echo "REUSE must be 0 or 1" >&2
    exit 1
fi

docker run --rm \
    --gpus all \
    --ipc=host \
    -v "${SOURCE_ROOT}:/workspace:ro" \
    -v "${DIFFSAE_ROOT}:/diffsae:ro" \
    -v "/home/huoju/leask/runs:/home/huoju/leask/runs" \
    -e "PYTHONPATH=/diffsae/src:/workspace/scripts" \
    -w /workspace \
    "${IMAGE}" \
    python3 scripts/export_m1960_m190_checkpoint_surface.py \
        --dataset "${DATASET}" \
        --dataset-root "${DATA_ROOT}/${DATASET}" \
        --checkpoint "${CHECKPOINT}" \
        --output-root "${RUN_ROOT}/surfaces" \
        --device cuda \
        --document-batch-size "${DOCUMENT_BATCH_SIZE}" \
        --query-batch-size "${QUERY_BATCH_SIZE}" \
        --document-active-k 64 \
        --query-active-k 80 \
        --input-dim 1024 \
        --feature-dim 16384 \
        --query-k3 8 \
        "${EXTRA_ARGS[@]}"
