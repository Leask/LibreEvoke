#!/usr/bin/env bash

set -euo pipefail

HOST_ROOT=${HOST_ROOT:-/home/huoju/leask}
CONTAINER_ROOT=${CONTAINER_ROOT:-$HOST_ROOT}
HF_CACHE=${HF_CACHE:-$HOST_ROOT/hf-cache}
REPO=${REPO:-$HOST_ROOT/m1000/psql_bm25s_sae_m1000}
RUN=${RUN:-$HOST_ROOT/runs/ii42-m1100-semantic-neighbor-posting-v1}
DATASETS_ROOT=${DATASETS_ROOT:-$HOST_ROOT/runs/ii42-m1050-broad-atom-posting-terms-v1/all-test}
DATASETS=${DATASETS:-"nfcorpus scifact fiqa"}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
MODEL_ID=${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
OUTPUT_NAME=${OUTPUT_NAME:-m1100_semantic_neighbor_posting.json}
SEED=${SEED:-1100}
LEARNING_RATE=${LEARNING_RATE:-0.001}
SEMANTIC_HARD_NEGATIVES_PER_QUERY=${SEMANTIC_HARD_NEGATIVES_PER_QUERY:-4}
SEMANTIC_MAX_PAIRS_PER_DATASET=${SEMANTIC_MAX_PAIRS_PER_DATASET:-2000}
SEMANTIC_PAIRS_ENABLED=${SEMANTIC_PAIRS_ENABLED:-1}
RANKING_EXPORT_DIR=${RANKING_EXPORT_DIR:-}
RANKING_EXPORT_K=${RANKING_EXPORT_K:-1000}
RANK_EPOCHS=${RANK_EPOCHS:-8}
MARGIN=${MARGIN:-0.08}
POSTING_SCORE_GAMMA=${POSTING_SCORE_GAMMA:-1.0}
LISTWISE_SCORE_GAMMA=${LISTWISE_SCORE_GAMMA:-}
LISTWISE_RANK_WEIGHT=${LISTWISE_RANK_WEIGHT:-0.0}
LISTWISE_TEMPERATURE=${LISTWISE_TEMPERATURE:-0.07}
TOP_RANK_PRESERVE_WEIGHT=${TOP_RANK_PRESERVE_WEIGHT:-0.0}
TOP_RANK_PRESERVE_MARGIN=${TOP_RANK_PRESERVE_MARGIN:-0.02}
TOP_RANK_PRESERVE_K=${TOP_RANK_PRESERVE_K:-4}
FANOUT_PENALTY=${FANOUT_PENALTY:-0.04}
QUERY_FANOUT_PENALTY=${QUERY_FANOUT_PENALTY:-0.01}
POSITIVE_COVERAGE_WEIGHT=${POSITIVE_COVERAGE_WEIGHT:-0.05}
NEGATIVE_OVERLAP_WEIGHT=${NEGATIVE_OVERLAP_WEIGHT:-0.02}
BACKGROUND_DOCS_PER_DATASET=${BACKGROUND_DOCS_PER_DATASET:-512}
BACKGROUND_PER_BATCH=${BACKGROUND_PER_BATCH:-32}
BACKGROUND_OVERLAP_WEIGHT=${BACKGROUND_OVERLAP_WEIGHT:-0.05}

mkdir -p "$RUN"

docker run --rm --gpus all --ipc=host \
    -e HF_HOME="$HF_CACHE" \
    -e HF_HUB_CACHE="$HF_CACHE/hub" \
    -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$HOST_ROOT":"$CONTAINER_ROOT" \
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
ranking_export_args=()
if [ -n '$RANKING_EXPORT_DIR' ]; then
    ranking_export_args+=(--ranking-export-dir '$RANKING_EXPORT_DIR')
    ranking_export_args+=(--ranking-export-k '$RANKING_EXPORT_K')
fi
semantic_args=()
if [ '$SEMANTIC_PAIRS_ENABLED' = '0' ]; then
    semantic_args+=(--disable-semantic-pairs)
fi
listwise_score_args=()
if [ -n '$LISTWISE_SCORE_GAMMA' ]; then
    listwise_score_args+=(--listwise-score-gamma '$LISTWISE_SCORE_GAMMA')
fi
dataset_args=()
for dataset in $DATASETS; do
    dataset_args+=(--dataset \"\$dataset\")
done
python3 scripts/research_sae_m1100_semantic_neighbor_posting.py \
    --datasets-root '$DATASETS_ROOT' \
    \"\${dataset_args[@]}\" \
    --output-json '$RUN/$OUTPUT_NAME' \
    --checkpoint-path '$RUN/${OUTPUT_NAME%.json}.pt' \
    --model-id '$MODEL_ID' \
    --seed '$SEED' \
    --trust-remote-code \
    --device cuda \
    --max-length 256 \
    --hidden-batch-size 16 \
    --latent-dims 4096 \
    --token-active-k 8 \
    --doc-post-active-k 96 \
    --query-post-active-k 80 \
    --pretrain-epochs 0 \
    --rank-epochs '$RANK_EPOCHS' \
    --rank-batch-size 8 \
    --learning-rate '$LEARNING_RATE' \
    --margin '$MARGIN' \
    --posting-score-gamma '$POSTING_SCORE_GAMMA' \
    \"\${listwise_score_args[@]}\" \
    --listwise-rank-weight '$LISTWISE_RANK_WEIGHT' \
    --listwise-temperature '$LISTWISE_TEMPERATURE' \
    --top-rank-preserve-weight '$TOP_RANK_PRESERVE_WEIGHT' \
    --top-rank-preserve-margin '$TOP_RANK_PRESERVE_MARGIN' \
    --top-rank-preserve-k '$TOP_RANK_PRESERVE_K' \
    --fanout-penalty '$FANOUT_PENALTY' \
    --query-fanout-penalty '$QUERY_FANOUT_PENALTY' \
    --positive-coverage-weight '$POSITIVE_COVERAGE_WEIGHT' \
    --negative-overlap-weight '$NEGATIVE_OVERLAP_WEIGHT' \
    --background-docs-per-dataset '$BACKGROUND_DOCS_PER_DATASET' \
    --background-per-batch '$BACKGROUND_PER_BATCH' \
    --background-overlap-weight '$BACKGROUND_OVERLAP_WEIGHT' \
    \"\${semantic_args[@]}\" \
    --semantic-candidate-docs-per-dataset 2048 \
    --semantic-positives-per-query 2 \
    --semantic-hard-negatives-per-query '$SEMANTIC_HARD_NEGATIVES_PER_QUERY' \
    --semantic-max-pairs-per-dataset '$SEMANTIC_MAX_PAIRS_PER_DATASET' \
    --semantic-pair-repeat 1 \
    --max-train-queries-per-dataset 300 \
    --max-pairs-per-dataset 2000 \
    --hard-negatives-per-query 4 \
    --positives-per-query 2 \
    \"\${ranking_export_args[@]}\" \
    --sae-scale 0.5 --sae-scale 1.0 --sae-scale 2.0
" >"$RUN/${OUTPUT_NAME%.json}.log" 2>&1
