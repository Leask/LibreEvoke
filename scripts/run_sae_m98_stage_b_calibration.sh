#!/usr/bin/env bash
set -euo pipefail

RUN=${RUN:-/home/huoju/leask/runs/m98-stage-b-ranking-calibration-v0}
REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
CORPUS=${CORPUS:-/home/huoju/leask/data/psql_bm25s_sae_m81/large-stage-a-v0-stable}
DENSE=${DENSE:-/home/huoju/leask/data/psql_bm25s_sae_m81/dense-cache-v0-stable-sharded}
IMG=${IMG:-leask/psql-bm25s-sae:pytorch26.03-aim}
CHECKPOINT=${CHECKPOINT:-/home/huoju/leask/runs/m96-k512-checkpoint-interp-v0/checkpoints/interp_alpha_0.35.pt}
EPOCHS=${EPOCHS:-240}

mkdir -p "$RUN"
cd "$REPO"

DENSE_ARGS=()
for dense_dir in "$DENSE"/documents/shard* "$DENSE"/queries/shard*; do
    DENSE_ARGS+=(--dense-cache-dir "$dense_dir")
done

docker run --rm --gpus all --ipc=host --user "$(id -u):$(id -g)" \
    -v "$REPO:/workspace" \
    -v /home/huoju/leask/data:/home/huoju/leask/data \
    -v /home/huoju/leask/runs:/home/huoju/leask/runs \
    -v /home/huoju/leask/aim:/workspace/leask/aim \
    -e PYTHONPATH=/workspace/scripts \
    -w /workspace "$IMG" \
    python3 scripts/research_sae_m98_stage_b_ranking_calibration.py \
        --corpus-dir "$CORPUS" \
        "${DENSE_ARGS[@]}" \
        --checkpoint "$CHECKPOINT" \
        --output-dir "$RUN" \
        --device cuda \
        --batch-size 512 \
        --epochs "$EPOCHS" \
        --cache-scores

