#!/usr/bin/env bash

set -euo pipefail

DEFAULT_REPO=/home/huoju/leask/psql_bm25s_sae
if [[ -d /home/huoju/Work/II-42-dev ]]; then
    DEFAULT_REPO=/home/huoju/Work/II-42-dev
fi
REPO=${REPO:-${DEFAULT_REPO}}
RUN=${RUN:-/home/huoju/leask/runs/ii42-m321-atom-pruning-diagnostic-v1}
DATASETS_ROOT=${DATASETS_ROOT:-/home/huoju/leask/runs/ii42-m1050-broad-atom-posting-terms-v1/all-test}
CHECKPOINT=${CHECKPOINT:-/home/huoju/leask/runs/ii42-m320-dense-assisted-posting-v1-seed1050-admission-prior005/m320_nfcorpus_scifact_seed1050_admission_prior005.pt}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
MODEL_ID=${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
OUTPUT_NAME=${OUTPUT_NAME:-m321_atom_pruning_seed1050.json}
DATASETS=${DATASETS:-"nfcorpus scifact"}
SEED=${SEED:-1050}
DF_RATIOS=${DF_RATIOS:-"1.0 0.75 0.5 0.35 0.25 0.15 0.1"}
UTILITY_KEEP_RATIOS=${UTILITY_KEEP_RATIOS:-"0.75 0.5 0.35 0.25 0.15"}
UTILITY_COST_ALPHA=${UTILITY_COST_ALPHA:-0.5}
UTILITY_FALSE_POSITIVE_WEIGHT=${UTILITY_FALSE_POSITIVE_WEIGHT:-0.25}
UTILITY_FALSE_POSITIVE_TOP_K=${UTILITY_FALSE_POSITIVE_TOP_K:-20}

mkdir -p "${RUN}"

dataset_args=()
for dataset in ${DATASETS}; do
    dataset_args+=(--dataset "${dataset}")
done

ratio_args=()
for ratio in ${DF_RATIOS}; do
    ratio_args+=(--max-atom-df-ratio "${ratio}")
done

utility_args=()
for ratio in ${UTILITY_KEEP_RATIOS}; do
    utility_args+=(--utility-keep-ratio "${ratio}")
done

docker run --rm --gpus all --ipc=host \
    -e HF_HOME=/home/huoju/leask/hf-cache \
    -e HF_HUB_CACHE=/home/huoju/leask/hf-cache/hub \
    -e PYTHONDONTWRITEBYTECODE=1 \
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
export PYTHONPATH='${REPO}/scripts'
python3 scripts/research_sae_m321_atom_pruning_diagnostic.py \
    --datasets-root '${DATASETS_ROOT}' \
    ${dataset_args[*]} \
    --checkpoint-path '${CHECKPOINT}' \
    --output-json '${RUN}/${OUTPUT_NAME}' \
    --model-id '${MODEL_ID}' \
    --trust-remote-code \
    --device cuda \
    --seed '${SEED}' \
    --max-length 256 \
    --hidden-batch-size 16 \
    --doc-post-active-k 96 \
    --query-post-active-k 80 \
    --max-train-queries-per-dataset 64 \
    --max-pairs-per-dataset 512 \
    --sae-scale 0.5 --sae-scale 1.0 --sae-scale 2.0 \
    ${ratio_args[*]} \
    ${utility_args[*]} \
    --utility-cost-alpha '${UTILITY_COST_ALPHA}' \
    --utility-false-positive-weight '${UTILITY_FALSE_POSITIVE_WEIGHT}' \
    --utility-false-positive-top-k '${UTILITY_FALSE_POSITIVE_TOP_K}'
" >"${RUN}/${OUTPUT_NAME%.json}.log" 2>&1
