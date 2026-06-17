#!/usr/bin/env bash

set -euo pipefail

REPO=${REPO:-/home/huoju/leask/m1000/psql_bm25s_sae_m1000}
RUN=${RUN:-/home/huoju/leask/runs/ii42-m1050-broad-atom-posting-terms-v1}
DATASETS_ROOT=${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m1050-broad-atom-posting-terms-v1/all-test}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
MODEL_ID=${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
OUTPUT_NAME=${OUTPUT_NAME:-m1050_broad_atom_posting_terms.json}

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
python3 scripts/research_sae_m1050_broad_atom_posting_terms.py \
    --datasets-root '$DATASETS_ROOT' \
    --dataset nfcorpus \
    --dataset scifact \
    --dataset fiqa \
    --output-json '$RUN/$OUTPUT_NAME' \
    --checkpoint-path '$RUN/${OUTPUT_NAME%.json}.pt' \
    --model-id '$MODEL_ID' \
    --trust-remote-code \
    --device cuda \
    --max-length 256 \
    --hidden-batch-size 16 \
    --latent-dims 4096 \
    --token-active-k 8 \
    --doc-post-active-k 96 \
    --query-post-active-k 80 \
    --pretrain-epochs 0 \
    --rank-epochs 8 \
    --rank-batch-size 8 \
    --learning-rate 0.001 \
    --margin 0.08 \
    --fanout-penalty 0.04 \
    --query-fanout-penalty 0.01 \
    --positive-coverage-weight 0.05 \
    --negative-overlap-weight 0.02 \
    --background-docs-per-dataset 512 \
    --background-per-batch 32 \
    --background-overlap-weight 0.05 \
    --max-train-queries-per-dataset 300 \
    --max-pairs-per-dataset 2000 \
    --hard-negatives-per-query 4 \
    --positives-per-query 2 \
    --sae-scale 0.5 --sae-scale 1.0 --sae-scale 2.0
" >"$RUN/${OUTPUT_NAME%.json}.log" 2>&1
