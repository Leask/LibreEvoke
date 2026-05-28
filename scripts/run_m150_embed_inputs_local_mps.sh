#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
VENV=${VENV:-/Volumes/Betty/Tmp/m150-embed-venv}
DATASET=${DATASET:?DATASET is required}
INPUT_ROOT=${INPUT_ROOT:-/Volumes/Betty/Tmp/m150-beir-prepared-from-xiaoni}
OUTPUT_ROOT=${OUTPUT_ROOT:-/Volumes/Betty/Tmp/m150-beir-embedded-local}
LOG_ROOT=${LOG_ROOT:-$REPO_ROOT/results/sae/m150}
SESSION=${SESSION:-m150_embed_${DATASET//[^A-Za-z0-9_]/_}_local_mps}
MODEL_ID=${MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
BATCH_SIZE=${BATCH_SIZE:-8}
QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE:-16}
MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-512}
MAX_TEXT_CHARS=${MAX_TEXT_CHARS:-6000}

mkdir -p "$LOG_ROOT"
LOG_PATH=${LOG_PATH:-$LOG_ROOT/$SESSION.log}

RUN_SCRIPT="$LOG_ROOT/$SESSION.sh"
cat >"$RUN_SCRIPT" <<SCRIPT
#!/usr/bin/env bash
set -euo pipefail

source '$VENV/bin/activate'
cd '$REPO_ROOT'
mkdir -p '$OUTPUT_ROOT/$DATASET'
python3 scripts/research_sae_m130_st_embed_jsonl.py \
    --input '$INPUT_ROOT/$DATASET/documents.input.jsonl' \
    --output '$OUTPUT_ROOT/$DATASET/documents.jsonl' \
    --model-id '$MODEL_ID' \
    --batch-size '$BATCH_SIZE' \
    --device mps \
    --trust-remote-code \
    --max-seq-length '$MAX_SEQ_LENGTH' \
    --max-text-chars '$MAX_TEXT_CHARS' \
    --resume \
    --progress-every 1000
python3 scripts/research_sae_m130_st_embed_jsonl.py \
    --input '$INPUT_ROOT/$DATASET/queries.input.jsonl' \
    --output '$OUTPUT_ROOT/$DATASET/queries.jsonl' \
    --model-id '$MODEL_ID' \
    --batch-size '$QUERY_BATCH_SIZE' \
    --device mps \
    --trust-remote-code \
    --max-seq-length '$MAX_SEQ_LENGTH' \
    --max-text-chars '$MAX_TEXT_CHARS' \
    --resume \
    --progress-every 1000
cp '$INPUT_ROOT/$DATASET/m150_prepare_summary.json' \
    '$OUTPUT_ROOT/$DATASET/m150_prepare_summary.json'
touch '$OUTPUT_ROOT/$DATASET/.materialized_done'
SCRIPT

chmod +x "$RUN_SCRIPT"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
tmux new-session -d -s "$SESSION" \
    "bash '$RUN_SCRIPT' 2>&1 | tee '$LOG_PATH'"
echo "started $SESSION; log=$LOG_PATH; output=$OUTPUT_ROOT/$DATASET"
