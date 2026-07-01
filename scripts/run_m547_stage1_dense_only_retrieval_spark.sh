#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m547-stage1-dense-only-retrieval-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export TASKS="${TASKS:-ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3}"
export GAMMAS="${GAMMAS:-m546_gamma_mean:1.02562527,m546_seed5478:1.02574456,m546_seed5479:1.02514839,m546_seed5480:1.02598300}"
export TOP_K="${TOP_K:-1000}"
export QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-32}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export COMPRESSED_BASELINES="${COMPRESSED_BASELINES:-1}"
export SEED="${SEED:-547}"
export RUN_NAME="${RUN_NAME:-broad10_m546_monotonic_dense_only_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-m547_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m547_${RUN_NAME}.md}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT" \
    --output-root "$OUTPUT_ROOT" \
    --tasks "$TASKS" \
    --gammas "$GAMMAS" \
    --top-k "$TOP_K" \
    --query-batch-size "$QUERY_BATCH_SIZE" \
    --doc-limit "$DOC_LIMIT" \
    --query-limit "$QUERY_LIMIT" \
    --seed "$SEED" \
    --json-name "$JSON_NAME" \
    --report-name "$REPORT_NAME"
)

if [[ "$COMPRESSED_BASELINES" == "1" ]]; then
    ARGS+=(--compressed-baselines)
else
    ARGS+=(--no-compressed-baselines)
fi

if [[ "$USE_DOCKER" == "1" ]]; then
    docker run --rm --ipc=host \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m547_stage1_dense_only_retrieval.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m547_stage1_dense_only_retrieval.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
