#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/huoju/leask/dev/ii42-m327-work}"
RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m1918-parent-continuation-v1}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/huoju/leask/runs/ii42-m1939-bm25-residual-observability-v1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${OUTPUT_DIR}/logs"
cd "${REPO_DIR}"

exec "${PYTHON_BIN}" \
    scripts/audit_m1939_bm25_residual_observability.py \
    --train-teacher \
    "${RUN_DIR}/teacher-observability-s1b-scaled/train.teacher.jsonl" \
    --heldout-teacher \
    "${RUN_DIR}/teacher-observability-s1b-scaled/heldout.teacher.jsonl" \
    --output "${OUTPUT_DIR}/m1939-bm25-residual-observability.json"
