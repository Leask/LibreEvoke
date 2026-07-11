#!/usr/bin/env bash
set -euo pipefail

SOURCE_ROOT="${SOURCE_ROOT:-/home/huoju/leask/dev/ii42-m327-work}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1569-impact-ordered-access-v1}"
RUN_NAME="${RUN_NAME:-m1569a-fiqa-impact-ordered-access-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
PYTHON_BIN="${PYTHON_BIN:-/home/huoju/leask/runs/ii42-m1530-retrieval-ursi-v1/venv/bin/python}"
BASIS="${BASIS:-/home/huoju/leask/runs/ii42-m1565-fixed-budget-route-frontier-v1/runs/m1565a-fiqa-fixed-budget-frontier-v1/route_basis.npz}"
BASIS_SHA256="${BASIS_SHA256:-46c2a0fe2b0b453c91d7bf40cecbab3e3c2bcbc02289ee88fd05400a91e4f9ee}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
M1568_ROOT="${M1568_ROOT:-/home/huoju/leask/runs/ii42-m1568-document-term-admission-v1/runs/m1568a-fiqa-document-term-admission-v1}"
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
    "${PYTHON_BIN}" scripts/audit_m1569_impact_ordered_access.py \
        --basis "${BASIS}" \
        --basis-sha256 "${BASIS_SHA256}" \
        --data-root "${DATA_ROOT}" \
        --m1568-summary "${M1568_ROOT}/summary.json" \
        --m1568-surface "${M1568_ROOT}/candidate_surface.npz" \
        --output-dir "${OUTPUT_DIR}" \
        --clearml-task "${RUN_NAME}" \
        2>&1 | tee "${LOG_DIR}/${RUN_NAME}.log"
