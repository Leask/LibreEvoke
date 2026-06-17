#!/usr/bin/env bash

set -euo pipefail

REPO=${REPO:-/home/huoju/leask/m1000/psql_bm25s_sae_m1000}
RUN=${RUN:-/home/huoju/leask/runs/ii42-m1030-direct-posting-objective-v1}
M1020_RUN=${M1020_RUN:-/home/huoju/leask/runs/ii42-m1020-token-hidden-posting-sae-v1}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
MODEL_ID=${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
DATASET=${DATASET:-nfcorpus}

WORK="$M1020_RUN/official/$DATASET"
mkdir -p "$RUN"

docker run --rm --gpus all --ipc=host \
    -e HF_HOME=/home/huoju/leask/hf-cache \
    -e HF_HUB_CACHE=/home/huoju/leask/hf-cache/hub \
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
python3 scripts/research_sae_m1030_direct_posting_objective.py \
    --dataset '$DATASET' \
    --dataset-root '$WORK' \
    --qrels-path '$WORK/quality_qrels.json' \
    --output-json '$RUN/${DATASET}_m1030_direct_posting_objective.json' \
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
    --pretrain-epochs 2 \
    --rank-epochs 3 \
    --rank-batch-size 8 \
    --learning-rate 0.0007 \
    --margin 0.1 \
    --hard-negatives-per-query 4 \
    --positives-per-query 2 \
    --sae-scale 0.5 --sae-scale 1.0 --sae-scale 2.0
" >"$RUN/${DATASET}_m1030_direct_posting_objective.log" 2>&1
