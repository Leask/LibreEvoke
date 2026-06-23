#!/usr/bin/env bash

set -euo pipefail

DEFAULT_REPO=/home/huoju/leask/psql_bm25s_sae
if [[ -d /home/huoju/Work/II-42-dev ]]; then
    DEFAULT_REPO=/home/huoju/Work/II-42-dev
fi
REPO=${REPO:-${DEFAULT_REPO}}
RUN=${RUN:-/home/huoju/leask/runs/ii42-m320-dense-assisted-posting-v1}
DATASETS_ROOT=${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m1050-broad-atom-posting-terms-v1/all-test}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
MODEL_ID=${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
OUTPUT_NAME=${OUTPUT_NAME:-m320_nfcorpus_scifact.json}
DATASETS=${DATASETS:-"nfcorpus scifact"}
LATENT_DIMS=${LATENT_DIMS:-2048}
RANK_EPOCHS=${RANK_EPOCHS:-4}
MAX_TRAIN_QUERIES=${MAX_TRAIN_QUERIES:-64}
MAX_PAIRS=${MAX_PAIRS:-512}
BACKGROUND_DOCS=${BACKGROUND_DOCS:-256}
BACKGROUND_PER_BATCH=${BACKGROUND_PER_BATCH:-16}
DENSE_TEACHER_WEIGHT=${DENSE_TEACHER_WEIGHT:-0.35}
BM25_COMPLEMENT_WEIGHT=${BM25_COMPLEMENT_WEIGHT:-0.05}
CLEARML_PROJECT=${CLEARML_PROJECT:-ii42-m320}
CLEARML_TASK_NAME=${CLEARML_TASK_NAME:-m320-nfcorpus-scifact-canary-v1}

mkdir -p "${RUN}"

dataset_args=()
for dataset in ${DATASETS}; do
    dataset_args+=(--dataset "${dataset}")
done

docker run --rm --gpus all --ipc=host \
    -e HF_HOME=/home/huoju/leask/hf-cache \
    -e HF_HUB_CACHE=/home/huoju/leask/hf-cache/hub \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
    -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
    -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
    -e CLEARML_CONFIG_FILE="${CLEARML_CONFIG_FILE:-/home/huoju/leask/clearml.conf}" \
    -v /home/huoju/leask:/home/huoju/leask \
    -v /home/huoju/Work:/home/huoju/Work \
    -w "${REPO}" \
    "${IMAGE}" \
    bash -lc "
set -euo pipefail
python3 - <<'PY'
import importlib.util
import subprocess
import sys

missing = [
    pkg for pkg in ('transformers', 'safetensors', 'clearml')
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
export PYTHONPATH='${REPO}/scripts'
python3 scripts/research_sae_m320_dense_assisted_posting_atoms.py \
    --datasets-root '${DATASETS_ROOT}' \
    ${dataset_args[*]} \
    --output-json '${RUN}/${OUTPUT_NAME}' \
    --checkpoint-path '${RUN}/${OUTPUT_NAME%.json}.pt' \
    --model-id '${MODEL_ID}' \
    --trust-remote-code \
    --device cuda \
    --max-length 256 \
    --hidden-batch-size 16 \
    --latent-dims '${LATENT_DIMS}' \
    --token-active-k 8 \
    --doc-post-active-k 96 \
    --query-post-active-k 80 \
    --pretrain-epochs 0 \
    --pretrain-max-tokens 2048 \
    --rank-epochs '${RANK_EPOCHS}' \
    --rank-batch-size 8 \
    --learning-rate 0.0007 \
    --margin 0.08 \
    --dense-teacher-weight '${DENSE_TEACHER_WEIGHT}' \
    --bm25-complement-weight '${BM25_COMPLEMENT_WEIGHT}' \
    --fanout-penalty 0.04 \
    --query-fanout-penalty 0.01 \
    --positive-coverage-weight 0.06 \
    --negative-overlap-weight 0.015 \
    --background-docs-per-dataset '${BACKGROUND_DOCS}' \
    --background-per-batch '${BACKGROUND_PER_BATCH}' \
    --background-overlap-weight 0.05 \
    --max-train-queries-per-dataset '${MAX_TRAIN_QUERIES}' \
    --max-pairs-per-dataset '${MAX_PAIRS}' \
    --hard-negatives-per-query 4 \
    --positives-per-query 2 \
    --sae-scale 0.5 --sae-scale 1.0 --sae-scale 2.0 \
    --clearml-project '${CLEARML_PROJECT}' \
    --clearml-task-name '${CLEARML_TASK_NAME}'
" >"${RUN}/${OUTPUT_NAME%.json}.log" 2>&1
