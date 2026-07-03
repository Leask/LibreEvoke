#!/usr/bin/env bash
set -euo pipefail

# M549U.0 locks the first-stage target before model training.
# It must reproduce canonical M549 tail768_1p025625 on the broad10 root.

export PYTHONPATH="${PYTHONPATH:-scripts}"
export SHARED_ROOT="${SHARED_ROOT:-/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks}"
export RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m549u-unified-output-compiler-v1}"
export PYDEPS="${PYDEPS:-/home/huoju/leask/runs/ii42-m520-support-target-ablation-v1/python-deps}"
export USE_DOCKER="${USE_DOCKER:-1}"
export DOCKER_IMAGE="${DOCKER_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
export TASKS="${TASKS:-ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3}"
export TOP_K="${TOP_K:-1000}"
export QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-32}"
export DOC_LIMIT="${DOC_LIMIT:-0}"
export QUERY_LIMIT="${QUERY_LIMIT:-0}"
export TRANSFORM_BLOCK_SIZE="${TRANSFORM_BLOCK_SIZE:-4096}"
export TEACHER_SAMPLE_ROWS="${TEACHER_SAMPLE_ROWS:-2048}"
export ACTIVE_DIMS="${ACTIVE_DIMS:-128}"
export SUPPORT_PREFIX="${SUPPORT_PREFIX:-512}"
export SUPPORT_TEMPERATURE="${SUPPORT_TEMPERATURE:-0.01}"
export MAX_RECALL_DROP="${MAX_RECALL_DROP:-0.0003}"
export MIN_OVERLAP_AT_100="${MIN_OVERLAP_AT_100:-0.994}"
export ACTIVE_DROP_TOLERANCE="${ACTIVE_DROP_TOLERANCE:-0}"
export SUPPORT_DROP_TOLERANCE="${SUPPORT_DROP_TOLERANCE:-0.0005}"
export METRIC_TOLERANCE="${METRIC_TOLERANCE:-0.00025}"
export OVERLAP_TOLERANCE="${OVERLAP_TOLERANCE:-0.00030}"
export KL_RELATIVE_TOLERANCE="${KL_RELATIVE_TOLERANCE:-0.002}"
export COMPRESSED_BASELINES="${COMPRESSED_BASELINES:-1}"
export STRICT="${STRICT:-1}"
export SEED="${SEED:-549}"
export RUN_NAME="${RUN_NAME:-m549u_teacher_audit_seed${SEED}}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$RUN_DIR/$RUN_NAME}"
export JSON_NAME="${JSON_NAME:-${RUN_NAME}.json}"
export REPORT_NAME="${REPORT_NAME:-${RUN_NAME}.md}"

mkdir -p "$OUTPUT_ROOT"

ARGS=(
    --shared-root "$SHARED_ROOT"
    --output-root "$OUTPUT_ROOT"
    --tasks "$TASKS"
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
    --metric-tolerance "$METRIC_TOLERANCE"
    --overlap-tolerance "$OVERLAP_TOLERANCE"
    --kl-relative-tolerance "$KL_RELATIVE_TOLERANCE"
    --seed "$SEED"
    --json-name "$JSON_NAME"
    --report-name "$REPORT_NAME"
)

if [[ "$COMPRESSED_BASELINES" == "1" ]]; then
    ARGS+=(--compressed-baselines)
else
    ARGS+=(--no-compressed-baselines)
fi

if [[ "$STRICT" == "1" ]]; then
    ARGS+=(--strict)
else
    ARGS+=(--no-strict)
fi

if [[ "$USE_DOCKER" == "1" ]]; then
    docker run --rm --ipc=host \
        -e PYTHONPATH=/workspace/scripts:/deps \
        -v /home/huoju/leask:/home/huoju/leask \
        -v "$PWD":/workspace \
        -v "$PYDEPS":/deps:ro \
        -w /workspace \
        "$DOCKER_IMAGE" \
        python scripts/research_sae_m549u_teacher_audit.py \
        "${ARGS[@]}" \
        2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
    exit "${PIPESTATUS[0]}"
fi

python3 scripts/research_sae_m549u_teacher_audit.py \
    "${ARGS[@]}" \
    2>&1 | tee "$OUTPUT_ROOT/${RUN_NAME}.log"
