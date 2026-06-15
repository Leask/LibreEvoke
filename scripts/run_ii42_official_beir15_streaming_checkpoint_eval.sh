#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-spark-1}
SPARK_SSH_OPTS=${SPARK_SSH_OPTS:-}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
REPO_DIR=${REPO_DIR:-/home/huoju/Work/II-42-dev-official-eval}
DIFFSAE_DIR=${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}
RUNS_ROOT=${RUNS_ROOT:-$REMOTE_ROOT/runs}
DATA_ROOT=${DATA_ROOT:-$REMOTE_ROOT/data}
IMAGE=${IMAGE:-leask/psql-bm25s-sae:pytorch26.03}

RUN_NAME=${RUN_NAME:-ii42-official-beir15-streaming-checkpoint-eval}
SESSION=${SESSION:-${RUN_NAME//[^A-Za-z0-9_]/_}}
LOG=${LOG:-$REMOTE_ROOT/logs/${RUN_NAME}.log}
CHECKPOINT=${CHECKPOINT:?CHECKPOINT is required}
MATERIALIZED_ROOT=${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}
SPLIT_NAME=${SPLIT_NAME:-all-test}
OFFICIAL_QUERY_REUSE_ROOTS=${OFFICIAL_QUERY_REUSE_ROOTS:-"$RUNS_ROOT/ii42-m160a-c6-fixed-policy-official-beir-v1/all-test $RUNS_ROOT/bm25sae-m150-c4-official-beir-df012-v2/all-test $RUNS_ROOT/bm25sae-m150-a1-c7-official-gate-v1/all-test $RUNS_ROOT/m130-official-beir/all-test"}
OFFICIAL_QUERY_REUSE_ROOTS_CSV=${OFFICIAL_QUERY_REUSE_ROOTS// /,}
BM25_RANKINGS_REUSE_ROOTS=${BM25_RANKINGS_REUSE_ROOTS:-}
BM25_RANKINGS_REUSE_ROOTS_CSV=${BM25_RANKINGS_REUSE_ROOTS// /,}

DATASETS=${DATASETS:-"nq dbpedia-entity hotpotqa fever climate-fever msmarco"}
DATASETS_CSV=${DATASETS// /,}

DOC_ACTIVE_K=${DOC_ACTIVE_K:-96}
QUERY_ACTIVE_K=${QUERY_ACTIVE_K:-96}
MAX_DF_RATIO=${MAX_DF_RATIO:-0.12}
TOP_K=${TOP_K:-100}
DOC_BATCH_SIZE=${DOC_BATCH_SIZE:-4096}
SAE_DOC_BATCH_SIZE=${SAE_DOC_BATCH_SIZE:-4096}
QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE:-64}
DEVICE=${DEVICE:-cuda}
FORCE=${FORCE:-0}
PPLX_MODEL_ID=${PPLX_MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
EMBED_QUERY_BATCH_SIZE=${EMBED_QUERY_BATCH_SIZE:-64}
PPLX_MAX_SEQ_LENGTH=${PPLX_MAX_SEQ_LENGTH:-0}
PPLX_MAX_TEXT_CHARS=${PPLX_MAX_TEXT_CHARS:-0}

SPARK_SSH_ARGS=()
if [ -n "$SPARK_SSH_OPTS" ]; then
    # Allows temporary routing through another Tailscale node when direct
    # Spark access is flaky, without changing the canonical remote host.
    read -r -a SPARK_SSH_ARGS <<<"$SPARK_SSH_OPTS"
fi

ssh "${SPARK_SSH_ARGS[@]}" "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    DIFFSAE_DIR="$DIFFSAE_DIR" \
    RUNS_ROOT="$RUNS_ROOT" \
    DATA_ROOT="$DATA_ROOT" \
    IMAGE="$IMAGE" \
    RUN_NAME="$RUN_NAME" \
    SESSION="$SESSION" \
    LOG="$LOG" \
    CHECKPOINT="$CHECKPOINT" \
    MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \
    SPLIT_NAME="$SPLIT_NAME" \
    OFFICIAL_QUERY_REUSE_ROOTS_CSV="$OFFICIAL_QUERY_REUSE_ROOTS_CSV" \
    BM25_RANKINGS_REUSE_ROOTS_CSV="$BM25_RANKINGS_REUSE_ROOTS_CSV" \
    DATASETS_CSV="$DATASETS_CSV" \
    DOC_ACTIVE_K="$DOC_ACTIVE_K" \
    QUERY_ACTIVE_K="$QUERY_ACTIVE_K" \
    MAX_DF_RATIO="$MAX_DF_RATIO" \
    TOP_K="$TOP_K" \
    DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
    SAE_DOC_BATCH_SIZE="$SAE_DOC_BATCH_SIZE" \
    QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    DEVICE="$DEVICE" \
    FORCE="$FORCE" \
    PPLX_MODEL_ID="$PPLX_MODEL_ID" \
    EMBED_QUERY_BATCH_SIZE="$EMBED_QUERY_BATCH_SIZE" \
    PPLX_MAX_SEQ_LENGTH="$PPLX_MAX_SEQ_LENGTH" \
    PPLX_MAX_TEXT_CHARS="$PPLX_MAX_TEXT_CHARS" \
    bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$REMOTE_ROOT/logs" "$REMOTE_ROOT/tmp" \
    "$RUNS_ROOT/$RUN_NAME/$SPLIT_NAME"

RUN_SCRIPT="$REMOTE_ROOT/tmp/${SESSION}.sh"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true

cat >"$RUN_SCRIPT" <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$REPO_DIR/scripts:$DIFFSAE_DIR/src:${PYTHONPATH:-}"

IFS=, read -r -a DATASET_LIST <<<"$DATASETS_CSV"
for DATASET in "${DATASET_LIST[@]}"; do
    echo "== $(date -Is) start $RUN_NAME/$SPLIT_NAME/$DATASET =="
    WORK_ROOT="$RUNS_ROOT/$RUN_NAME/$SPLIT_NAME/$DATASET"
    EVAL_JSON="$WORK_ROOT/eval/m110_full_corpus_index_eval.json"

    if [ "$FORCE" != "1" ] && [ -s "$EVAL_JSON" ]; then
        echo "skip completed $DATASET"
        continue
    fi

    mkdir -p "$WORK_ROOT"
    rm -f "$WORK_ROOT/bm25_rankings_cache.jsonl"
    python3 "$REPO_DIR/scripts/research_sae_prepare_official_beir_dataset.py" \
        --beir-root "$DATA_ROOT/beir_official" \
        --dataset "$DATASET" \
        --output-root "$WORK_ROOT" \
        --split-name "$SPLIT_NAME" \
        --qrel-doc-id-prefix "beir15:$DATASET:d:"

    ln -sf "$MATERIALIZED_ROOT/$DATASET/documents.jsonl" \
        "$WORK_ROOT/documents.jsonl"

    QUERY_REUSED=0
    IFS=, read -r -a REUSE_ROOT_LIST <<<"$OFFICIAL_QUERY_REUSE_ROOTS_CSV"
    for REUSE_ROOT in "${REUSE_ROOT_LIST[@]}"; do
        if [ -f "$REUSE_ROOT/$DATASET/queries.jsonl" ]; then
            ln -sf "$REUSE_ROOT/$DATASET/queries.jsonl" \
                "$WORK_ROOT/queries.jsonl"
            QUERY_REUSED=1
            echo "reuse official query embeddings: $REUSE_ROOT/$DATASET"
            break
        fi
    done

    if [ -n "${BM25_RANKINGS_REUSE_ROOTS_CSV:-}" ]; then
        IFS=, read -r -a RANKINGS_ROOT_LIST \
            <<<"$BM25_RANKINGS_REUSE_ROOTS_CSV"
        for RANKINGS_ROOT in "${RANKINGS_ROOT_LIST[@]}"; do
            RANKINGS_PATH="$RANKINGS_ROOT/$DATASET/eval/"\
"m110_full_corpus_rankings.jsonl"
            if [ -f "$RANKINGS_PATH" ]; then
                ln -sf "$RANKINGS_PATH" \
                    "$WORK_ROOT/bm25_rankings_cache.jsonl"
                echo "reuse BM25 rankings: $RANKINGS_ROOT/$DATASET"
                break
            fi
        done
    fi

    if [ -f "$WORK_ROOT/bm25_rankings_cache.jsonl" ] \
        && [ -f "$WORK_ROOT/queries.jsonl" ]
    then
        WORK_ROOT="$WORK_ROOT" python3 - <<'PY'
import json
import os
from pathlib import Path

work_root = Path(os.environ['WORK_ROOT'])
queries_path = work_root / 'queries.jsonl'
rankings_path = work_root / 'bm25_rankings_cache.jsonl'

query_ids: set[str] = set()
with queries_path.open(encoding='utf-8') as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        query_ids.add(str(row.get('_id') or row.get('id')))

ranked_ids: set[str] = set()
with rankings_path.open(encoding='utf-8') as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        ranked_ids.add(str(row.get('query_id')))

missing = sorted(query_ids - ranked_ids)
if missing:
    print(
        'discard incomplete BM25 rankings cache: '
        f'missing={len(missing)} first={missing[0]}'
    )
    rankings_path.unlink()
else:
    print(
        'BM25 rankings cache coverage ok: '
        f'queries={len(query_ids)}'
    )
PY
    fi

    SAFE_DATASET=${DATASET//[^A-Za-z0-9_]/_}
    CONTAINER="${SESSION}_${SAFE_DATASET}"
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
    docker run --rm \
        --name "$CONTAINER" \
        --gpus all \
        --shm-size 8g \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -v "$REPO_DIR:/workspace" \
        -v "$DIFFSAE_DIR:/diffsae-codex" \
        -v "$REMOTE_ROOT:$REMOTE_ROOT" \
        -w /workspace \
        "$IMAGE" \
        bash -lc "
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
if [ '$QUERY_REUSED' != '1' ]; then
    python3 scripts/research_sae_m130_st_embed_jsonl.py \
        --input '$WORK_ROOT/queries.input.jsonl' \
        --output '$WORK_ROOT/queries.jsonl' \
        --model-id '$PPLX_MODEL_ID' \
        --batch-size '$EMBED_QUERY_BATCH_SIZE' \
        --device cuda \
        --trust-remote-code \
        --max-seq-length '$PPLX_MAX_SEQ_LENGTH' \
        --max-text-chars '$PPLX_MAX_TEXT_CHARS' \
        --resume \
        --progress-every 1000
fi
read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py '$CHECKPOINT'
)
BM25_RANKINGS_ARG=()
if [ -f '$WORK_ROOT/bm25_rankings_cache.jsonl' ]; then
    BM25_RANKINGS_ARG=(
        --bm25-rankings-cache '$WORK_ROOT/bm25_rankings_cache.jsonl'
    )
fi
python3 scripts/research_sae_m110_streaming_full_corpus_eval.py \
    --corpus-root '$WORK_ROOT' \
    --checkpoint '$CHECKPOINT' \
    --output-dir '$WORK_ROOT/eval' \
    --write-rankings \
    \"\${BM25_RANKINGS_ARG[@]}\" \
    --score-fusion-sae-weight \"\$SAE_WEIGHT\" \
    --score-fusion-bm25-weight \"\$BM25_WEIGHT\" \
    --doc-active-k '$DOC_ACTIVE_K' \
    --query-active-k '$QUERY_ACTIVE_K' \
    --max-df-ratio '$MAX_DF_RATIO' \
    --top-k '$TOP_K' \
    --query-batch-size '$QUERY_BATCH_SIZE' \
    --doc-batch-size '$DOC_BATCH_SIZE' \
    --sae-doc-batch-size '$SAE_DOC_BATCH_SIZE' \
    --device '$DEVICE'
"
    echo "== $(date -Is) done $RUN_NAME/$SPLIT_NAME/$DATASET =="
done
SCRIPT

chmod +x "$RUN_SCRIPT"
tmux new-session -d -s "$SESSION" \
    "env REMOTE_ROOT='$REMOTE_ROOT' REPO_DIR='$REPO_DIR' \
DIFFSAE_DIR='$DIFFSAE_DIR' RUNS_ROOT='$RUNS_ROOT' \
DATA_ROOT='$DATA_ROOT' IMAGE='$IMAGE' RUN_NAME='$RUN_NAME' \
SESSION='$SESSION' CHECKPOINT='$CHECKPOINT' \
MATERIALIZED_ROOT='$MATERIALIZED_ROOT' SPLIT_NAME='$SPLIT_NAME' \
OFFICIAL_QUERY_REUSE_ROOTS_CSV='$OFFICIAL_QUERY_REUSE_ROOTS_CSV' \
BM25_RANKINGS_REUSE_ROOTS_CSV='$BM25_RANKINGS_REUSE_ROOTS_CSV' \
DATASETS_CSV='$DATASETS_CSV' DOC_ACTIVE_K='$DOC_ACTIVE_K' \
QUERY_ACTIVE_K='$QUERY_ACTIVE_K' MAX_DF_RATIO='$MAX_DF_RATIO' \
TOP_K='$TOP_K' DOC_BATCH_SIZE='$DOC_BATCH_SIZE' \
SAE_DOC_BATCH_SIZE='$SAE_DOC_BATCH_SIZE' \
QUERY_BATCH_SIZE='$QUERY_BATCH_SIZE' DEVICE='$DEVICE' \
FORCE='$FORCE' PPLX_MODEL_ID='$PPLX_MODEL_ID' \
EMBED_QUERY_BATCH_SIZE='$EMBED_QUERY_BATCH_SIZE' \
PPLX_MAX_SEQ_LENGTH='$PPLX_MAX_SEQ_LENGTH' \
PPLX_MAX_TEXT_CHARS='$PPLX_MAX_TEXT_CHARS' \
bash '$RUN_SCRIPT' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG; run=$RUNS_ROOT/$RUN_NAME"
REMOTE
