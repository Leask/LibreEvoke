#!/usr/bin/env bash
set -euo pipefail

# M550 starts the BM25-aware stage after M549.  It trains a query-heldout
# residual scorer over M549 + lexical BM25 candidate unions.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m550-bm25-aware-trained-fusion-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export TASKS="${TASKS:-ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3}"
export TOP_K="${TOP_K:-1000}"
export CANDIDATE_TOP_K="${CANDIDATE_TOP_K:-1000}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export TRAIN_FRACTION="${TRAIN_FRACTION:-0.6}"
export BM25_K1="${BM25_K1:-0.9}"
export BM25_B="${BM25_B:-0.4}"
export FIXED_ALPHAS="${FIXED_ALPHAS:-0.05,0.10,0.15,0.18,0.20,0.30}"
export GATE_ALPHA="${GATE_ALPHA:-0.10}"
export GATE_EPOCHS="${GATE_EPOCHS:-200}"
export GATE_LEARNING_RATE="${GATE_LEARNING_RATE:-0.05}"
export RESIDUAL_SCALE="${RESIDUAL_SCALE:-0.25}"
export LEARNING_RATE="${LEARNING_RATE:-0.08}"
export EPOCHS="${EPOCHS:-80}"
export L2="${L2:-0.001}"
export MAX_POSITIVES_PER_QUERY="${MAX_POSITIVES_PER_QUERY:-8}"
export MAX_NEGATIVES_PER_QUERY="${MAX_NEGATIVES_PER_QUERY:-32}"
export NEGATIVE_RNG_FRACTION="${NEGATIVE_RNG_FRACTION:-0.25}"
export M549_TAIL_TOP_K="${M549_TAIL_TOP_K:-768}"
export M549_TAIL_GAMMA="${M549_TAIL_GAMMA:-1.02562527}"
export TRANSFORM_BLOCK_SIZE="${TRANSFORM_BLOCK_SIZE:-4096}"
export SEED="${SEED:-550}"
export RUN_NAME="${RUN_NAME:-broad10_bm25_trained_fusion_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-m550_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m550_${RUN_NAME}.md}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --top-k "$TOP_K"
    --candidate-top-k "$CANDIDATE_TOP_K"
    --query-limit "$QUERY_LIMIT"
    --doc-limit "$DOC_LIMIT"
    --train-fraction "$TRAIN_FRACTION"
    --bm25-k1 "$BM25_K1"
    --bm25-b "$BM25_B"
    --fixed-alphas "$FIXED_ALPHAS"
    --gate-alpha "$GATE_ALPHA"
    --gate-epochs "$GATE_EPOCHS"
    --gate-learning-rate "$GATE_LEARNING_RATE"
    --residual-scale "$RESIDUAL_SCALE"
    --learning-rate "$LEARNING_RATE"
    --epochs "$EPOCHS"
    --l2 "$L2"
    --max-positives-per-query "$MAX_POSITIVES_PER_QUERY"
    --max-negatives-per-query "$MAX_NEGATIVES_PER_QUERY"
    --negative-rng-fraction "$NEGATIVE_RNG_FRACTION"
    --m549-tail-top-k "$M549_TAIL_TOP_K"
    --m549-tail-gamma "$M549_TAIL_GAMMA"
    --transform-block-size "$TRANSFORM_BLOCK_SIZE"
    --seed "$SEED"
    --json-name "$JSON_NAME"
    --report-name "$REPORT_NAME"
)

if [[ "$USE_DOCKER" == "1" ]]; then
    docker run --rm --ipc=host \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m550_bm25_aware_trained_fusion.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m550_bm25_aware_trained_fusion.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
