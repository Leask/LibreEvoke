#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m104-postings-stage-b-ranker-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}
CORPUS_ROOT=${CORPUS_ROOT:-/home/huoju/leask/runs/m97-stage-a-validation-v2/m21_payload_root/m97_stage_a_eval}
M101_EXPORT_JSON=${M101_EXPORT_JSON:-/home/huoju/leask/runs/m101-batched-stage-b-ranker-v0/m101_stage_b_ranker_export.json}
LATENT_RUN=${LATENT_RUN:-m96_k512}
ACTIVE_DIMS=${ACTIVE_DIMS:-8}
POSTINGS_PER_DIM=${POSTINGS_PER_DIM:-16}
BM25_CANDIDATE_K=${BM25_CANDIDATE_K:-100}
EPOCHS=${EPOCHS:-260}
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
    python3 scripts/research_sae_m104_postings_stage_b_ranker.py \
        --corpus-root "$CORPUS_ROOT" \
        --latent-run "$LATENT_RUN" \
        --m101-export-json "$M101_EXPORT_JSON" \
        --output-dir "$RUN" \
        --active-dims "$ACTIVE_DIMS" \
        --postings-per-dim "$POSTINGS_PER_DIM" \
        --bm25-candidate-k "$BM25_CANDIDATE_K" \
        --epochs "$EPOCHS" \
        --max-queries "$MAX_QUERIES" \
        --device cuda
