#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
REPO="${REPO:-/home/huoju/leask/dev/ii42-m327-work}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1518-df-flops-paired-smoke-v1}"
M1510_ROOT="${M1510_ROOT:-/home/huoju/leask/runs/ii42-m1510-external-sparse-v1}"
EXTERNAL_ROOT="${EXTERNAL_ROOT:-${M1510_ROOT}/external/splare-demo}"
ADAPTER_PATH="${ADAPTER_PATH:-${EXTERNAL_ROOT}/artifacts_v3}"
VENV="${VENV:-${M1510_ROOT}/venv}"
HF_HOME="${HF_HOME:-${M1510_ROOT}/hf}"
DATA_DIR="${DATA_DIR:-${RUN_ROOT}/data/en-msmarco}"
MIN_FREE_GB="${MIN_FREE_GB:-30}"
MAX_STEPS="${MAX_STEPS:-400}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
EVAL_EVERY="${EVAL_EVERY:-100}"
EVAL_SAMPLES="${EVAL_SAMPLES:-64}"
MODES="${MODES:-flops df-flops}"
RUN_GATE="${RUN_GATE:-1}"
DF_LOSS_SCALE="${DF_LOSS_SCALE:-1.0}"
ALPHA="${ALPHA:-0.10}"
BETA="${BETA:-10.0}"
FLOPS_METRICS="${FLOPS_METRICS:-${RUN_ROOT}/runs/flops/metrics.jsonl}"
CLEARML_TASK_PREFIX="${CLEARML_TASK_PREFIX:-m1518-s1}"

free_kb="$(df -Pk "$(dirname "${RUN_ROOT}")" | awk 'NR==2 {print $4}')"
required_kb="$((MIN_FREE_GB * 1024 * 1024))"
if ((free_kb < required_kb)); then
    printf 'refusing M1518: free_kb=%s required_kb=%s\n' \
        "${free_kb}" "${required_kb}" >&2
    exit 75
fi

mkdir -p "${RUN_ROOT}/logs" "${DATA_DIR}"

if [[ ! -s "${DATA_DIR}/manifest.json" ]]; then
    docker run --rm --ipc=host \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${REPO}" \
        -e HF_HOME="${HF_HOME}" \
        -e TOKENIZERS_PARALLELISM=false \
        "${IMAGE}" \
        "${VENV}/bin/python" \
            scripts/prepare_m1518_splare_df_flops_data.py \
            --output-dir "${DATA_DIR}" \
            --train-size 10000 \
            --validation-size 1000 \
            --n-negs 8 \
            --seed 1518 \
        2>&1 | tee "${RUN_ROOT}/logs/prepare-data.log"
fi

for mode in ${MODES}; do
    output_dir="${RUN_ROOT}/runs/${mode}"
    if [[ -s "${output_dir}/summary.json" ]]; then
        printf 'skip completed mode=%s\n' "${mode}"
        continue
    fi
    mkdir -p "${output_dir}"
    docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${REPO}" \
        -e HF_HOME="${HF_HOME}" \
        -e TOKENIZERS_PARALLELISM=false \
        -e CLEARML_API_HOST="${CLEARML_API_HOST:-http://100.116.110.26:8008}" \
        -e CLEARML_WEB_HOST="${CLEARML_WEB_HOST:-http://100.116.110.26:8080}" \
        -e CLEARML_FILES_HOST="${CLEARML_FILES_HOST:-http://100.116.110.26:8081}" \
        "${IMAGE}" \
        "${VENV}/bin/python" \
            scripts/train_m1518_splare_df_flops.py \
            --external-src "${EXTERNAL_ROOT}/src" \
            --adapter-path "${ADAPTER_PATH}" \
            --train-data "${DATA_DIR}/train.jsonl" \
            --validation-data "${DATA_DIR}/validation.jsonl" \
            --output-dir "${output_dir}" \
            --mode "${mode}" \
            --max-steps "${MAX_STEPS}" \
            --grad-accum "${GRAD_ACCUM}" \
            --eval-every "${EVAL_EVERY}" \
            --eval-samples "${EVAL_SAMPLES}" \
            --df-loss-scale "${DF_LOSS_SCALE}" \
            --alpha "${ALPHA}" \
            --beta "${BETA}" \
            --clearml-project 'II42/M1518' \
            --clearml-task "${CLEARML_TASK_PREFIX}-${mode}" \
        2>&1 | tee "${RUN_ROOT}/logs/${mode}.log"
done

if [[ "${RUN_GATE}" == "1" ]]; then
    docker run --rm --ipc=host \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${REPO}" \
        "${IMAGE}" \
        "${VENV}/bin/python" \
            scripts/evaluate_m1518_paired_gate.py \
            --flops-metrics "${FLOPS_METRICS}" \
            --df-flops-metrics "${RUN_ROOT}/runs/df-flops/metrics.jsonl" \
            --output "${RUN_ROOT}/m1518_s1_paired_gate.json" \
        2>&1 | tee "${RUN_ROOT}/logs/paired-gate.log"
fi
