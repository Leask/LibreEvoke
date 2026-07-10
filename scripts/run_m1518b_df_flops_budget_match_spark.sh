#!/usr/bin/env bash
set -euo pipefail

REPO="${REPO:-/home/huoju/leask/dev/ii42-m327-work}"
BASE_ROOT="${BASE_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1518b-df-flops-budget-match-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
VENV="${VENV:-/home/huoju/leask/runs/ii42-m1510-external-sparse-v1/venv}"
DERIVATION="${RUN_ROOT}/m1518b_df_budget_scale.json"

mkdir -p "${RUN_ROOT}"

docker run --rm --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${REPO}" \
    "${IMAGE}" \
    "${VENV}/bin/python" \
        scripts/derive_m1518_df_budget_scale.py \
        --flops-metrics "${BASE_ROOT}/runs/flops/metrics.jsonl" \
        --df-flops-metrics "${BASE_ROOT}/runs/df-flops/metrics.jsonl" \
        --output "${DERIVATION}"

df_loss_scale="$(python3 -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["df_loss_scale"])' \
    "${DERIVATION}")"

RUN_ROOT="${RUN_ROOT}" \
DATA_DIR="${BASE_ROOT}/data/en-msmarco" \
MODES='df-flops' \
DF_LOSS_SCALE="${df_loss_scale}" \
FLOPS_METRICS="${BASE_ROOT}/runs/flops/metrics.jsonl" \
CLEARML_TASK_PREFIX='m1518b-s1-budget-match' \
bash scripts/run_m1518_df_flops_paired_smoke_spark.sh
