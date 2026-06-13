#!/usr/bin/env bash

set -euo pipefail

REPO_DIR="${REPO_DIR:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-/home/huoju/leask/diffsae-codex}"
RUN_NAME="${RUN_NAME:-m200-stage2-time-sweep-v1}"
SESSION="${SESSION:-${RUN_NAME//[^A-Za-z0-9_]/_}}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/huoju/leask/runs/m200/$RUN_NAME}"
LOG="${LOG:-/home/huoju/leask/logs/${RUN_NAME}.log}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

CORPUS_ROOT="${CORPUS_ROOT:-/home/huoju/leask/runs/ii42-m160a-stage-d1-m150-subset-q500-eval-corpus-v1}"
REFERENCE_RANKINGS="${REFERENCE_RANKINGS:-/home/huoju/leask/runs/m200/m160a-stagea-v1beststep129k-origschedule-bf16-compile-fused-v2-eval/fixed_eval/m200_v2_latest/m110_full_corpus_rankings.jsonl}"
BASELINE_EVAL="${BASELINE_EVAL:-/home/huoju/leask/runs/m200/m160a-stagea-v1beststep129k-origschedule-bf16-compile-fused-v2-eval/fixed_eval/m200_v2_latest/m110_full_corpus_index_eval.json}"

BASELINE_CKPT="${BASELINE_CKPT:-/home/huoju/leask/runs/m200/m160a-stagea-v1beststep129k-origschedule-bf16-compile-fused-v2/bm25sae_stagea_latest.pt}"
SEED207_5K_BEST="${SEED207_5K_BEST:-/home/huoju/leask/runs/m200/m200-b0-topk-a2-balanced-evalv2-seed207-5k/bm25sae_stagea_best.pt}"
SEED207_5K_LATEST="${SEED207_5K_LATEST:-/home/huoju/leask/runs/m200/m200-b0-topk-a2-balanced-evalv2-seed207-5k/bm25sae_stagea_latest.pt}"

EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$(dirname "$LOG")" "$OUTPUT_DIR"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session already exists: $SESSION" >&2
    exit 1
fi

tmux new-session -d -s "$SESSION" "
docker run --rm \
  --gpus all \
  --shm-size 16g \
  -e PYTHONPATH=/workspace/scripts:/diffsae-codex/src \
  -v '$REPO_DIR:/workspace' \
  -v '$DIFFSAE_DIR:/diffsae-codex' \
  -v /home/huoju/leask:/home/huoju/leask \
  -w /workspace \
  '$IMAGE' \
  bash -lc \"python3 scripts/research_sae_m200_stage2_posthoc_sweep.py \
    --corpus-root '$CORPUS_ROOT' \
    --reference-rankings '$REFERENCE_RANKINGS' \
    --baseline-eval '$BASELINE_EVAL' \
    --output-dir '$OUTPUT_DIR' \
    --checkpoint m200_v2_latest='$BASELINE_CKPT' \
    --checkpoint m200_b0_a2_seed207_5k_best='$SEED207_5K_BEST' \
    --checkpoint m200_b0_a2_seed207_5k_latest='$SEED207_5K_LATEST' \
    --max-df-ratios 0.12 \
    --idf-alphas 0.00 \
    --query-high-df-prune-fracs 0.00 \
    \$EXTRA_ARGS\" \
  2>&1 | tee '$LOG'
"

echo "started $SESSION"
echo "log=$LOG"
echo "output=$OUTPUT_DIR"
