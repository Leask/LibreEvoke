#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1513-ssr-grouped-canary-v1}"
DATA_DIR="${DATA_DIR:-${RUN_ROOT}/data/msmarco/passage}"
OUTPUT_SUBDIR="${OUTPUT_SUBDIR:-s1-paper-aligned-200steps}"
MODEL_NAME="${MODEL_NAME:-bert-base-uncased}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-10000}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-1000}"
MAX_STEPS="${MAX_STEPS:-200}"
WARMUP_STEPS="${WARMUP_STEPS:-20}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
EVAL_STEPS="${EVAL_STEPS:-50}"
SAVE_STEPS="${SAVE_STEPS:-50}"
RUN_NAME="${RUN_NAME:-m1513-s1-paper-aligned}"
FREEZE_BACKBONE="${FREEZE_BACKBONE:-0}"

FREEZE_BACKBONE_ARG=""
if [[ "${FREEZE_BACKBONE}" == "1" ]]; then
    FREEZE_BACKBONE_ARG="--freeze-backbone"
fi

docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${RUN_ROOT}" \
    "${IMAGE}" \
    bash -lc "
        set -euo pipefail
        export HF_HOME='${RUN_ROOT}/hf'
        export TOKENIZERS_PARALLELISM=false
        V='${RUN_ROOT}/venv'
        exec \"\${V}/bin/python\" -m ssr.train \\
            --model-name '${MODEL_NAME}' \\
            --n-latents 16384 \\
            --topk 32 \\
            --auxk 2048 \\
            --query-length 32 \\
            --document-length 32 \\
            --sae-token-scope non-cls \\
            --recon-coef 1.0 \\
            --recon-4k-coef 0.125 \\
            --auxk-coef 0.03125 \\
            --ucl-coef 0.1 \\
            --maxsim-coef 0.05 \\
            --dataset msmarco-passage \\
            --data-dir '${DATA_DIR}' \\
            --sample-format triplet \\
            --max-train-samples '${MAX_TRAIN_SAMPLES}' \\
            --max-eval-samples '${MAX_EVAL_SAMPLES}' \\
            --skip-triplet-eval \\
            --output-dir '${RUN_ROOT}/models/${OUTPUT_SUBDIR}' \\
            --run-name '${RUN_NAME}' \\
            --epochs 2 \\
            --max-steps '${MAX_STEPS}' \\
            --batch-size '${BATCH_SIZE}' \\
            --eval-batch-size '${EVAL_BATCH_SIZE}' \\
            --learning-rate 0.001 \\
            --warmup-steps '${WARMUP_STEPS}' \\
            --save-initial \\
            ${FREEZE_BACKBONE_ARG} \\
            --fp16 \\
            --logging-steps 1 \\
            --eval-steps '${EVAL_STEPS}' \\
            --save-strategy steps \\
            --save-steps '${SAVE_STEPS}' \\
            --report-to none
    "
