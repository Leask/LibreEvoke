#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m102-runtime-scorer-candidate-path-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}
SCORE_CACHE=${SCORE_CACHE:-/home/huoju/leask/runs/m98-stage-b-ranking-calibration-v0/m98_candidate_scores.pt}
EXPORT_JSON=${EXPORT_JSON:-/home/huoju/leask/runs/m101-batched-stage-b-ranker-v0/m101_stage_b_ranker_export.json}
BM25_BUDGETS=${BM25_BUDGETS:-5,10,20,40,80,120,200}
SAE_BUDGETS=${SAE_BUDGETS:-5,10,20,40,80,120,200}

mkdir -p "$RUN"
cd "$REPO"

docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$REPO:/workspace" \
    -v /home/huoju/leask/data:/home/huoju/leask/data \
    -v /home/huoju/leask/runs:/home/huoju/leask/runs \
    -v /home/huoju/leask/aim:/workspace/leask/aim \
    -e PYTHONPATH=/workspace/scripts \
    -w /workspace "$IMG" \
    python3 scripts/research_sae_m102_runtime_scorer_candidate_path.py \
        --score-cache "$SCORE_CACHE" \
        --export-json "$EXPORT_JSON" \
        --output-dir "$RUN" \
        --bm25-budgets "$BM25_BUDGETS" \
        --sae-budgets "$SAE_BUDGETS" \
        --device cuda
