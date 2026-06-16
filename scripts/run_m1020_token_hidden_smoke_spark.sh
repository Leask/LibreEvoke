#!/usr/bin/env bash

set -euo pipefail

REPO=${REPO:-/home/huoju/leask/m1000/psql_bm25s_sae_m1000}
RUN=${RUN:-/home/huoju/leask/runs/ii42-m1020-token-hidden-posting-sae-v1}
BEIR=${BEIR:-/home/huoju/leask/data/beir_official}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
MODEL_ID=${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
DATASETS=${DATASETS:-nfcorpus scifact}

mkdir -p "$RUN"

for DATASET in $DATASETS; do
    WORK="$RUN/official/$DATASET"
    mkdir -p "$WORK"
    python3 "$REPO/scripts/research_sae_prepare_official_beir_dataset.py" \
        --beir-root "$BEIR" \
        --dataset "$DATASET" \
        --output-root "$WORK" \
        --split-name m1020-token-hidden-smoke

    docker run --rm --gpus all --ipc=host \
        -e CLEARML_API_HOST=${CLEARML_API_HOST:-http://100.116.110.26:8008} \
        -e CLEARML_WEB_HOST=${CLEARML_WEB_HOST:-http://100.116.110.26:8080} \
        -e CLEARML_FILES_HOST=${CLEARML_FILES_HOST:-http://100.116.110.26:8081} \
        -e CLEARML_API_ACCESS_KEY=${CLEARML_API_ACCESS_KEY:-leask} \
        -e CLEARML_API_SECRET_KEY=${CLEARML_API_SECRET_KEY:-leask} \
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
    pkg for pkg in ('transformers', 'clearml', 'safetensors')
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
python3 scripts/research_sae_m1020_token_hidden_posting_sae.py \
    --dataset '$DATASET' \
    --dataset-root '$WORK' \
    --qrels-path '$WORK/quality_qrels.json' \
    --output-json '$RUN/${DATASET}_m1020_token_hidden.json' \
    --model-id '$MODEL_ID' \
    --trust-remote-code \
    --device cuda \
    --max-length 256 \
    --hidden-batch-size 16 \
    --train-max-docs 1500 \
    --train-max-queries 512 \
    --max-train-tokens 180000 \
    --latent-dims 4096 \
    --token-active-k 8 \
    --doc-post-active-k 96 \
    --query-post-active-k 80 \
    --epochs 4 \
    --train-batch-size 1024 \
    --sae-scale 0.5 --sae-scale 1.0 --sae-scale 2.0 \
    --clearml-project ii42-m1000 \
    --clearml-task-name m1020-token-hidden-$DATASET
" >"$RUN/${DATASET}_m1020_token_hidden.log" 2>&1

    echo "done $DATASET"
done
