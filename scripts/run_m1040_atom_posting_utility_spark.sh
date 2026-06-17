#!/usr/bin/env bash

set -euo pipefail

REPO=${REPO:-/home/huoju/leask/m1000/psql_bm25s_sae_m1000}
RUN=${RUN:-/home/huoju/leask/runs/ii42-m1040-atom-posting-utility-v1}
M1020_RUN=${M1020_RUN:-/home/huoju/leask/runs/ii42-m1020-token-hidden-posting-sae-v1}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
MODEL_ID=${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
DATASET=${DATASET:-nfcorpus}
OUTPUT_NAME=${OUTPUT_NAME:-${DATASET}_m1040_atom_posting_utility.json}
LOG_NAME=${LOG_NAME:-${OUTPUT_NAME%.json}.log}
BACKGROUND_DOCS=${BACKGROUND_DOCS:-0}
BACKGROUND_PER_BATCH=${BACKGROUND_PER_BATCH:-0}
BACKGROUND_OVERLAP_WEIGHT=${BACKGROUND_OVERLAP_WEIGHT:-0.0}
PRETRAIN_EPOCHS=${PRETRAIN_EPOCHS:-2}
RANK_EPOCHS=${RANK_EPOCHS:-3}
LEARNING_RATE=${LEARNING_RATE:-0.0005}
FANOUT_PENALTY=${FANOUT_PENALTY:-0.04}
QUERY_FANOUT_PENALTY=${QUERY_FANOUT_PENALTY:-0.01}

WORK="$M1020_RUN/official/$DATASET"
mkdir -p "$RUN"

docker run --rm --gpus all --ipc=host \
    -e HF_HOME=/home/huoju/leask/hf-cache \
    -e HF_HUB_CACHE=/home/huoju/leask/hf-cache/hub \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "$REPO" \
    "$IMAGE" \
    bash -lc "
set -euo pipefail
python3 - <<'PY'
import importlib.util
import subprocess
import sys

missing = [
    pkg for pkg in ('transformers', 'safetensors')
    if importlib.util.find_spec(pkg) is None
]
if missing:
    subprocess.check_call([
        sys.executable,
        '-m',
        'pip',
        'install',
        '--quiet',
        *missing,
    ])
PY
export PYTHONPATH=$REPO/scripts
python3 scripts/research_sae_m1040_atom_posting_utility.py \
    --dataset '$DATASET' \
    --dataset-root '$WORK' \
    --qrels-path '$WORK/quality_qrels.json' \
    --output-json '$RUN/$OUTPUT_NAME' \
    --model-id '$MODEL_ID' \
    --trust-remote-code \
    --device cuda \
    --max-length 256 \
    --hidden-batch-size 16 \
    --latent-dims 4096 \
    --token-active-k 8 \
    --doc-post-active-k 96 \
    --query-post-active-k 80 \
    --pretrain-max-docs 1000 \
    --pretrain-max-queries 256 \
    --pretrain-max-tokens 120000 \
    --pretrain-epochs '$PRETRAIN_EPOCHS' \
    --rank-epochs '$RANK_EPOCHS' \
    --rank-batch-size 8 \
    --learning-rate '$LEARNING_RATE' \
    --margin 0.08 \
    --fanout-penalty '$FANOUT_PENALTY' \
    --query-fanout-penalty '$QUERY_FANOUT_PENALTY' \
    --positive-coverage-weight 0.05 \
    --negative-overlap-weight 0.02 \
    --background-docs '$BACKGROUND_DOCS' \
    --background-per-batch '$BACKGROUND_PER_BATCH' \
    --background-overlap-weight '$BACKGROUND_OVERLAP_WEIGHT' \
    --hard-negatives-per-query 4 \
    --positives-per-query 2 \
    --sae-scale 0.5 --sae-scale 1.0 --sae-scale 2.0
" >"$RUN/$LOG_NAME" 2>&1
