#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m107-export-transfer-eval-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}
CORPUS_ROOT=${CORPUS_ROOT:-/home/huoju/leask/runs/m97-stage-a-validation-v2/m21_payload_root/m97_stage_a_eval}
EXPORT_JSON=${EXPORT_JSON:?set EXPORT_JSON to a Stage-B export JSON}
LATENT_RUN=${LATENT_RUN:-m96_k512}
CANDIDATE_CONFIGS=${CANDIDATE_CONFIGS:-8:16:100,8:32:100,16:16:100,16:32:100}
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
    python3 scripts/research_sae_m107_export_transfer_eval.py \
        --corpus-root "$CORPUS_ROOT" \
        --latent-run "$LATENT_RUN" \
        --export-json "$EXPORT_JSON" \
        --output-dir "$RUN" \
        --candidate-configs "$CANDIDATE_CONFIGS" \
        --max-queries "$MAX_QUERIES" \
        --device cuda
