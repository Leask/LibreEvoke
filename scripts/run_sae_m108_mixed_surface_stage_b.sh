#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m108-mixed-surface-stage-b-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}
PRIMARY_ROOT=${PRIMARY_ROOT:-/home/huoju/leask/runs/m107-m81-fulltrain-m96-materialized/m21_payload_root/m107_m81_fulltrain}
TRANSFER_ROOT=${TRANSFER_ROOT:-/home/huoju/leask/runs/m97-stage-a-validation-v2/m21_payload_root/m97_stage_a_eval}
LATENT_RUN=${LATENT_RUN:-m96_k512}
CANDIDATE_CONFIGS=${CANDIDATE_CONFIGS:-8:16:100,8:32:100,16:16:100,16:32:100}
EPOCHS=${EPOCHS:-260}
TRANSFER_WEIGHT=${TRANSFER_WEIGHT:-1.0}
TRANSFER_TRAIN_WEIGHT=${TRANSFER_TRAIN_WEIGHT:-0.0}
NORMALIZATION_MODE=${NORMALIZATION_MODE:-primary}
MAX_QUERIES=${MAX_QUERIES:-0}

mkdir -p "$RUN"
cd "$REPO"

docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$REPO:/workspace" \
    -v /home/huoju/leask/data:/home/huoju/leask/data \
    -v /home/huoju/leask/runs:/home/huoju/leask/runs \
    -v /home/huoju/leask/aim:/workspace/leask/aim \
    -e PYTHONPATH=/workspace/scripts \
    -w /workspace "$IMG" \
    python3 scripts/research_sae_m108_mixed_surface_stage_b.py \
        --corpus-root "$PRIMARY_ROOT" \
        --transfer-corpus-root "$TRANSFER_ROOT" \
        --latent-run "$LATENT_RUN" \
        --output-dir "$RUN" \
        --candidate-configs "$CANDIDATE_CONFIGS" \
        --epochs "$EPOCHS" \
        --transfer-selection-weight "$TRANSFER_WEIGHT" \
        --transfer-train-weight "$TRANSFER_TRAIN_WEIGHT" \
        --normalization-mode "$NORMALIZATION_MODE" \
        --max-queries "$MAX_QUERIES" \
        --device cuda
