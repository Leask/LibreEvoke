#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m101-batched-stage-b-ranker-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}
SCORE_CACHE=${SCORE_CACHE:-/home/huoju/leask/runs/m98-stage-b-ranking-calibration-v0/m98_candidate_scores.pt}
M100_JSON=${M100_JSON:-/home/huoju/leask/runs/m100-stage-b-robustness-sweep-v0/m100_stage_b_robustness_sweep.json}
EPOCHS=${EPOCHS:-220}

mkdir -p "$RUN"
cd "$REPO"

docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$REPO:/workspace" \
    -v /home/huoju/leask/data:/home/huoju/leask/data \
    -v /home/huoju/leask/runs:/home/huoju/leask/runs \
    -v /home/huoju/leask/aim:/workspace/leask/aim \
    -e PYTHONPATH=/workspace/scripts \
    -w /workspace "$IMG" \
    python3 scripts/research_sae_m101_batched_stage_b_ranker.py \
        --score-cache "$SCORE_CACHE" \
        --m100-json "$M100_JSON" \
        --output-dir "$RUN" \
        --device cuda \
        --epochs "$EPOCHS"

