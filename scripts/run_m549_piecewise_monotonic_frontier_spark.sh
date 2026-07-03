#!/usr/bin/env bash
set -euo pipefail

# M549 stays before BM25/search-aware training.  It evaluates deterministic
# rank-piecewise monotonic transforms as a stricter continuation of M548.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m549-bm25-pre-piecewise-monotonic-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export TASKS="${TASKS:-ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3}"
export TRANSFORMS="${TRANSFORMS:-gamma_1p025625=global:1.02562527,tail128_1p04=tail:128:1.04,tail128_1p06=tail:128:1.06,tail256_1p04=tail:256:1.04,tail256_1p06=tail:256:1.06,tail512_1p06=tail:512:1.06,band128_512=band:128:1.0:512:1.02562527:1.06}"
export COMPILER_CHECKPOINTS="${COMPILER_CHECKPOINTS:-}"
export COMPILER_DEVICE="${COMPILER_DEVICE:-cpu}"
export COMPILER_BATCH_SIZE="${COMPILER_BATCH_SIZE:-2048}"
export TOP_K="${TOP_K:-1000}"
export QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-32}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export PRESERVE_QREL_DOCS="${PRESERVE_QREL_DOCS:-0}"
export TRANSFORM_BLOCK_SIZE="${TRANSFORM_BLOCK_SIZE:-4096}"
export TEACHER_SAMPLE_ROWS="${TEACHER_SAMPLE_ROWS:-2048}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export SUPPORT_PREFIX="${SUPPORT_PREFIX:-512}"
export SUPPORT_TEMPERATURE="${SUPPORT_TEMPERATURE:-0.01}"
export MAX_RECALL_DROP="${MAX_RECALL_DROP:-0.0003}"
export MIN_OVERLAP_AT_100="${MIN_OVERLAP_AT_100:-0.994}"
export ACTIVE_DROP_TOLERANCE="${ACTIVE_DROP_TOLERANCE:-0.0}"
export SUPPORT_DROP_TOLERANCE="${SUPPORT_DROP_TOLERANCE:-0.0005}"
export COMPRESSED_BASELINES="${COMPRESSED_BASELINES:-1}"
export SEED="${SEED:-549}"
export RUN_NAME="${RUN_NAME:-broad10_piecewise_frontier_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-m549_${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-m549_${RUN_NAME}.md}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
    --transforms "$TRANSFORMS"
    --compiler-checkpoints "$COMPILER_CHECKPOINTS"
    --compiler-device "$COMPILER_DEVICE"
    --compiler-batch-size "$COMPILER_BATCH_SIZE"
    --top-k "$TOP_K"
    --query-batch-size "$QUERY_BATCH_SIZE"
    --doc-limit "$DOC_LIMIT"
    --query-limit "$QUERY_LIMIT"
    --transform-block-size "$TRANSFORM_BLOCK_SIZE"
    --teacher-sample-rows "$TEACHER_SAMPLE_ROWS"
    --active-dims "$ACTIVE_DIMS"
    --support-prefix "$SUPPORT_PREFIX"
    --support-temperature "$SUPPORT_TEMPERATURE"
    --max-recall-drop "$MAX_RECALL_DROP"
    --min-overlap-at-100 "$MIN_OVERLAP_AT_100"
    --active-drop-tolerance "$ACTIVE_DROP_TOLERANCE"
    --support-drop-tolerance "$SUPPORT_DROP_TOLERANCE"
    --seed "$SEED"
    --json-name "$JSON_NAME"
    --report-name "$REPORT_NAME"
)

if [[ "$PRESERVE_QREL_DOCS" == "1" ]]; then
    ARGS+=(--preserve-qrel-docs)
else
    ARGS+=(--no-preserve-qrel-docs)
fi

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
        python scripts/research_sae_m549_piecewise_monotonic_frontier.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m549_piecewise_monotonic_frontier.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
