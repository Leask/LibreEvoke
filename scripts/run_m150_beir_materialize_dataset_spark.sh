#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-huoju@100.123.2.95}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
REPO_DIR=${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}
RUNS_ROOT=${RUNS_ROOT:-$REMOTE_ROOT/runs}
DATA_ROOT=${DATA_ROOT:-$REMOTE_ROOT/data}
IMAGE=${IMAGE:-leask/psql-bm25s-sae:pytorch26.03}
DOCKER_GPUS=${DOCKER_GPUS:-all}
PIP_INSTALL_EMBED_DEPS=${PIP_INSTALL_EMBED_DEPS:-0}
PIP_SENTENCE_TRANSFORMERS=${PIP_SENTENCE_TRANSFORMERS:-sentence-transformers==5.5.0}
PIP_TRANSFORMERS=${PIP_TRANSFORMERS:-transformers==5.8.1}

DATASET=${DATASET:?DATASET is required}
RUN_ROOT=${RUN_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}
BEIR_ROOT=${BEIR_ROOT:-$DATA_ROOT/beir_official}
WORK_ROOT=${WORK_ROOT:-$RUN_ROOT/$DATASET}
SAFE_DATASET=${DATASET//[^A-Za-z0-9_]/_}
SESSION=${SESSION:-bm25sae_m150_materialize_$SAFE_DATASET}
CONTAINER=${CONTAINER:-$SESSION}
LOG=${LOG:-$REMOTE_ROOT/logs/${SESSION}.log}

PPLX_MODEL_ID=${PPLX_MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
DOC_BATCH_SIZE=${DOC_BATCH_SIZE:-8}
QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE:-16}
PPLX_MAX_SEQ_LENGTH=${PPLX_MAX_SEQ_LENGTH:-512}
PPLX_MAX_TEXT_CHARS=${PPLX_MAX_TEXT_CHARS:-6000}
SYNTHETIC_QUERY_LIMIT=${SYNTHETIC_QUERY_LIMIT:-50000}
SYNTHETIC_QUERY_STRIDE=${SYNTHETIC_QUERY_STRIDE:-100}
SKIP_PREPARE_IF_EXISTS=${SKIP_PREPARE_IF_EXISTS:-0}

ssh "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    BEIR_ROOT="$BEIR_ROOT" \
    WORK_ROOT="$WORK_ROOT" \
    DATASET="$DATASET" \
    SESSION="$SESSION" \
    CONTAINER="$CONTAINER" \
    LOG="$LOG" \
    IMAGE="$IMAGE" \
    DOCKER_GPUS="$DOCKER_GPUS" \
    PIP_INSTALL_EMBED_DEPS="$PIP_INSTALL_EMBED_DEPS" \
    PIP_SENTENCE_TRANSFORMERS="$PIP_SENTENCE_TRANSFORMERS" \
    PIP_TRANSFORMERS="$PIP_TRANSFORMERS" \
    PPLX_MODEL_ID="$PPLX_MODEL_ID" \
    DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
    QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    PPLX_MAX_SEQ_LENGTH="$PPLX_MAX_SEQ_LENGTH" \
    PPLX_MAX_TEXT_CHARS="$PPLX_MAX_TEXT_CHARS" \
    SYNTHETIC_QUERY_LIMIT="$SYNTHETIC_QUERY_LIMIT" \
    SYNTHETIC_QUERY_STRIDE="$SYNTHETIC_QUERY_STRIDE" \
    SKIP_PREPARE_IF_EXISTS="$SKIP_PREPARE_IF_EXISTS" \
    bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$REMOTE_ROOT/logs" "$REMOTE_ROOT/tmp"
RUN_SCRIPT="$REMOTE_ROOT/tmp/${SESSION}.sh"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

cat > "$RUN_SCRIPT" <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$REPO_DIR/scripts"
if [ "$SKIP_PREPARE_IF_EXISTS" = "1" ] \
    && [ -s "$WORK_ROOT/documents.input.jsonl" ] \
    && [ -s "$WORK_ROOT/queries.input.jsonl" ]; then
    echo "skip prepare: existing M150 input files found in $WORK_ROOT"
else
    python3 "$REPO_DIR/scripts/research_sae_m150_prepare_beir_dataset.py" \
        --beir-root "$BEIR_ROOT" \
        --dataset "$DATASET" \
        --output-root "$(dirname "$WORK_ROOT")" \
        --max-text-chars "$PPLX_MAX_TEXT_CHARS" \
        --synthetic-query-limit "$SYNTHETIC_QUERY_LIMIT" \
        --synthetic-query-stride "$SYNTHETIC_QUERY_STRIDE"
fi

docker run --rm \
    --name "$CONTAINER" \
    --gpus "$DOCKER_GPUS" \
    --shm-size 8g \
    -e "HF_HOME=$REMOTE_ROOT/hf-cache" \
    -e "HF_HUB_CACHE=$REMOTE_ROOT/hf-cache/hub" \
    -e "TRANSFORMERS_CACHE=$REMOTE_ROOT/hf-cache/transformers" \
    -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
    -v "$REPO_DIR:/workspace" \
    -v "$REMOTE_ROOT:$REMOTE_ROOT" \
    -w /workspace \
    "$IMAGE" \
bash -lc "
set -euo pipefail
export PYTHONPATH=/workspace/scripts
if [ '$PIP_INSTALL_EMBED_DEPS' = '1' ]; then
    python3 -m pip install --quiet '$PIP_SENTENCE_TRANSFORMERS'
    python3 -m pip install --quiet --force-reinstall --no-deps '$PIP_TRANSFORMERS'
fi
python3 - <<'PY'
import sentence_transformers
import transformers

print(
    'embed_deps '
    f'sentence_transformers={sentence_transformers.__version__} '
    f'transformers={transformers.__version__}',
    flush=True,
)
PY
python3 scripts/research_sae_m130_st_embed_jsonl.py \
    --input '$WORK_ROOT/documents.input.jsonl' \
    --output '$WORK_ROOT/documents.jsonl' \
    --model-id '$PPLX_MODEL_ID' \
    --batch-size '$DOC_BATCH_SIZE' \
    --device cuda \
    --trust-remote-code \
    --max-seq-length '$PPLX_MAX_SEQ_LENGTH' \
    --max-text-chars '$PPLX_MAX_TEXT_CHARS' \
    --resume \
    --progress-every 1000
python3 scripts/research_sae_m130_st_embed_jsonl.py \
    --input '$WORK_ROOT/queries.input.jsonl' \
    --output '$WORK_ROOT/queries.jsonl' \
    --model-id '$PPLX_MODEL_ID' \
    --batch-size '$QUERY_BATCH_SIZE' \
    --device cuda \
    --trust-remote-code \
    --max-seq-length '$PPLX_MAX_SEQ_LENGTH' \
    --max-text-chars '$PPLX_MAX_TEXT_CHARS' \
    --resume \
    --progress-every 1000
"
touch "$WORK_ROOT/.materialized_done"
SCRIPT

chmod +x "$RUN_SCRIPT"
tmux new-session -d -s "$SESSION" \
    "env REMOTE_ROOT='$REMOTE_ROOT' REPO_DIR='$REPO_DIR' \
BEIR_ROOT='$BEIR_ROOT' WORK_ROOT='$WORK_ROOT' DATASET='$DATASET' \
CONTAINER='$CONTAINER' IMAGE='$IMAGE' DOCKER_GPUS='$DOCKER_GPUS' \
PIP_INSTALL_EMBED_DEPS='$PIP_INSTALL_EMBED_DEPS' \
PIP_SENTENCE_TRANSFORMERS='$PIP_SENTENCE_TRANSFORMERS' \
PIP_TRANSFORMERS='$PIP_TRANSFORMERS' \
PPLX_MODEL_ID='$PPLX_MODEL_ID' \
DOC_BATCH_SIZE='$DOC_BATCH_SIZE' QUERY_BATCH_SIZE='$QUERY_BATCH_SIZE' \
PPLX_MAX_SEQ_LENGTH='$PPLX_MAX_SEQ_LENGTH' \
PPLX_MAX_TEXT_CHARS='$PPLX_MAX_TEXT_CHARS' \
SYNTHETIC_QUERY_LIMIT='$SYNTHETIC_QUERY_LIMIT' \
SYNTHETIC_QUERY_STRIDE='$SYNTHETIC_QUERY_STRIDE' \
SKIP_PREPARE_IF_EXISTS='$SKIP_PREPARE_IF_EXISTS' \
bash '$RUN_SCRIPT' 2>&1 | tee '$LOG'"
echo "started $SESSION; log=$LOG; work=$WORK_ROOT"
REMOTE
