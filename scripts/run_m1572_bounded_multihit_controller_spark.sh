#!/usr/bin/env bash
set -euo pipefail

SOURCE_ROOT="${SOURCE_ROOT:-/home/huoju/leask/dev/ii42-m327-work}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1572-bounded-multihit-controller-v1}"
RUN_NAME="${RUN_NAME:-m1572a-fiqa-bounded-multihit-controller-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
PYTHON_BIN="${PYTHON_BIN:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv/bin/python}"
DENSE_BASIS="${DENSE_BASIS:-/home/huoju/leask/runs/ii42-m1565-fixed-budget-route-frontier-v1/runs/m1565a-fiqa-fixed-budget-frontier-v1/route_basis.npz}"
DENSE_BASIS_SHA256="${DENSE_BASIS_SHA256:-46c2a0fe2b0b453c91d7bf40cecbab3e3c2bcbc02289ee88fd05400a91e4f9ee}"
M1571_ROOT="${M1571_ROOT:-/home/huoju/leask/runs/ii42-m1571-overlapping-lsh-posting-v1/runs/m1571a-fiqa-overlapping-lsh-posting-v1}"
M1565_SUMMARY="${M1565_SUMMARY:-/home/huoju/leask/runs/ii42-m1565-fixed-budget-route-frontier-v1/runs/m1565a-fiqa-fixed-budget-frontier-v1/summary.json}"
REFERENCE_ROOT="${REFERENCE_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
OUTPUT_DIR="${RUN_ROOT}/runs/${RUN_NAME}"
LOG_DIR="${RUN_ROOT}/logs"

mkdir -p "${LOG_DIR}"

docker run --rm \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_ROOT}" \
    -e CLEARML_CONFIG_FILE=/home/huoju/leask/clearml.conf \
    -e CLEARML_API_HOST=http://100.116.110.26:8008 \
    -e CLEARML_WEB_HOST=http://100.116.110.26:8080 \
    -e CLEARML_FILES_HOST=http://100.116.110.26:8081 \
    "${IMAGE}" \
    "${PYTHON_BIN}" scripts/audit_m1572_bounded_multihit_controller.py \
        --dense-basis "${DENSE_BASIS}" \
        --dense-basis-sha256 "${DENSE_BASIS_SHA256}" \
        --lsh-basis "${M1571_ROOT}/lsh_basis.npz" \
        --m1565-summary "${M1565_SUMMARY}" \
        --m1571-summary "${M1571_ROOT}/summary.json" \
        --reference-root "${REFERENCE_ROOT}" \
        --output-dir "${OUTPUT_DIR}" \
        --clearml-task "${RUN_NAME}" \
        2>&1 | tee "${LOG_DIR}/${RUN_NAME}.log"
