#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1516-splare-df-budget-v1}"
M1510_ROOT="${M1510_ROOT:-/home/huoju/leask/runs/ii42-m1510-external-sparse-v1}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"

mkdir -p "${RUN_ROOT}/results"

docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${RUN_ROOT}" \
    -e OPENBLAS_NUM_THREADS=1 \
    -e OMP_NUM_THREADS=1 \
    "${IMAGE}" \
    nice -n 10 python3 scripts/audit_m1516_splare_df_budget.py \
    --data-root "${DATA_ROOT}" \
    --artifact-root "${M1510_ROOT}/results" \
    --datasets nfcorpus scifact fiqa \
    --output results/m1516_splare_df_budget_capacity.json \
    --retrieval-k 1000
