#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-spark-1}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
REPO_DIR=${REPO_DIR:-/home/huoju/Work/II-42-dev-official-eval}
DIFFSAE_DIR=${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}
RUNS_ROOT=${RUNS_ROOT:-$REMOTE_ROOT/runs}
DATA_ROOT=${DATA_ROOT:-$REMOTE_ROOT/data}
IMAGE=${IMAGE:-leask/psql-bm25s-sae:pytorch26.03}

RUN_NAME=${RUN_NAME:-ii42-m170a-stagea-official-gate-v1}
SESSION=${SESSION:-ii42_m170a_stagea_gate_v1}
LOG=${LOG:-$REMOTE_ROOT/logs/${RUN_NAME}.log}
M170A_RUN=${M170A_RUN:-$RUNS_ROOT/ii42-m170a-broad-m150loss-v1}
BEST_CHECKPOINT=${BEST_CHECKPOINT:-$M170A_RUN/bm25sae_stagea_best.pt}
LATEST_CHECKPOINT=${LATEST_CHECKPOINT:-$M170A_RUN/bm25sae_stagea_latest.pt}
MATERIALIZED_ROOT=${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}
SPLIT_NAME=${SPLIT_NAME:-all-test}

OFFICIAL_QUERY_REUSE_ROOTS=${OFFICIAL_QUERY_REUSE_ROOTS:-"$RUNS_ROOT/ii42-m160a-c6-fixed-policy-official-beir-v1/all-test $RUNS_ROOT/bm25sae-m150-c4-official-beir-df012-v2/all-test $RUNS_ROOT/bm25sae-m150-a1-c7-official-gate-v1/all-test $RUNS_ROOT/m130-official-beir/all-test"}
OFFICIAL_QUERY_REUSE_ROOTS_CSV=${OFFICIAL_QUERY_REUSE_ROOTS// /,}
BM25_RANKINGS_REUSE_ROOTS=${BM25_RANKINGS_REUSE_ROOTS:-"$RUNS_ROOT/ii42-m160a-c6-fixed-policy-official-beir-v1/all-test $RUNS_ROOT/bm25sae-m150-c4-official-beir-df012-v2/all-test $RUNS_ROOT/bm25sae-m150-a1-c7-official-gate-v1/all-test $RUNS_ROOT/m130-official-beir/all-test"}
BM25_RANKINGS_REUSE_ROOTS_CSV=${BM25_RANKINGS_REUSE_ROOTS// /,}

DATASETS=${DATASETS:-"nfcorpus scifact arguana scidocs fiqa trec-covid webis-touche2020 cqadupstack quora nq dbpedia-entity hotpotqa fever climate-fever msmarco"}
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

ssh "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    DIFFSAE_DIR="$DIFFSAE_DIR" \
    RUNS_ROOT="$RUNS_ROOT" \
    DATA_ROOT="$DATA_ROOT" \
    IMAGE="$IMAGE" \
    RUN_NAME="$RUN_NAME" \
    SESSION="$SESSION" \
    LOG="$LOG" \
    BEST_CHECKPOINT="$BEST_CHECKPOINT" \
    LATEST_CHECKPOINT="$LATEST_CHECKPOINT" \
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

mkdir -p "$REMOTE_ROOT/logs" "$REMOTE_ROOT/tmp" "$RUNS_ROOT/$RUN_NAME"

for checkpoint in "$BEST_CHECKPOINT" "$LATEST_CHECKPOINT"; do
    if [ ! -f "$checkpoint" ]; then
        echo "missing checkpoint: $checkpoint" >&2
        exit 1
    fi
done
for dir in "$REPO_DIR" "$DIFFSAE_DIR" "$MATERIALIZED_ROOT"; do
    if [ ! -d "$dir" ]; then
        echo "missing required directory: $dir" >&2
        exit 1
    fi
done

RUN_SCRIPT="$REMOTE_ROOT/tmp/${SESSION}.sh"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true

cat >"$RUN_SCRIPT" <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$REPO_DIR/scripts:$DIFFSAE_DIR/src:${PYTHONPATH:-}"

SPECS=(
    "best:$BEST_CHECKPOINT"
    "latest:$LATEST_CHECKPOINT"
)

IFS=, read -r -a DATASET_LIST <<<"$DATASETS_CSV"
for SPEC in "${SPECS[@]}"; do
    LABEL=${SPEC%%:*}
    CHECKPOINT=${SPEC#*:}
    echo "== $(date -Is) start checkpoint $LABEL $CHECKPOINT =="

    for DATASET in "${DATASET_LIST[@]}"; do
        echo "== $(date -Is) start $RUN_NAME/$LABEL/$SPLIT_NAME/$DATASET =="
        WORK_ROOT="$RUNS_ROOT/$RUN_NAME/$LABEL/$SPLIT_NAME/$DATASET"
        EVAL_JSON="$WORK_ROOT/eval/m110_full_corpus_index_eval.json"

        if [ "$FORCE" != "1" ] && [ -s "$EVAL_JSON" ]; then
            echo "skip completed $LABEL/$DATASET"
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
                    if CACHE_STATUS=$(python3 - \
                        "$WORK_ROOT/queries.input.jsonl" \
                        "$RANKINGS_PATH" <<'PY'
import json
import sys

queries_path, rankings_path = sys.argv[1:3]
queries = set()
with open(queries_path, encoding='utf-8') as handle:
    for line in handle:
        if not line.strip():
            continue
        queries.add(str(json.loads(line)['id']))

seen = set()
with open(rankings_path, encoding='utf-8') as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        query_id = row.get('query_id') or row.get('id')
        if query_id is not None:
            seen.add(str(query_id))

missing = sorted(queries - seen)
if missing:
    print(f'missing:{len(missing)}:{missing[0]}')
    raise SystemExit(1)
print(f'ok:{len(seen)}')
PY
                    ); then
                        ln -sf "$RANKINGS_PATH" \
                            "$WORK_ROOT/bm25_rankings_cache.jsonl"
                        echo "reuse BM25 rankings: $RANKINGS_ROOT/$DATASET "\
"$CACHE_STATUS"
                        break
                    fi
                    echo "skip incomplete BM25 rankings: "\
"$RANKINGS_ROOT/$DATASET $CACHE_STATUS"
                fi
            done
        fi

        SAFE_DATASET=${DATASET//[^A-Za-z0-9_]/_}
        CONTAINER="${SESSION}_${LABEL}_${SAFE_DATASET}"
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
        echo "== $(date -Is) done $RUN_NAME/$LABEL/$SPLIT_NAME/$DATASET =="
    done
done
SCRIPT

chmod +x "$RUN_SCRIPT"
tmux new-session -d -s "$SESSION" \
    "env REMOTE_ROOT='$REMOTE_ROOT' REPO_DIR='$REPO_DIR' \
DIFFSAE_DIR='$DIFFSAE_DIR' RUNS_ROOT='$RUNS_ROOT' \
DATA_ROOT='$DATA_ROOT' IMAGE='$IMAGE' RUN_NAME='$RUN_NAME' \
SESSION='$SESSION' BEST_CHECKPOINT='$BEST_CHECKPOINT' \
LATEST_CHECKPOINT='$LATEST_CHECKPOINT' \
MATERIALIZED_ROOT='$MATERIALIZED_ROOT' SPLIT_NAME='$SPLIT_NAME' \
OFFICIAL_QUERY_REUSE_ROOTS_CSV='$OFFICIAL_QUERY_REUSE_ROOTS_CSV' \
BM25_RANKINGS_REUSE_ROOTS_CSV='$BM25_RANKINGS_REUSE_ROOTS_CSV' \
DATASETS_CSV='$DATASETS_CSV' DOC_ACTIVE_K='$DOC_ACTIVE_K' \
QUERY_ACTIVE_K='$QUERY_ACTIVE_K' MAX_DF_RATIO='$MAX_DF_RATIO' \
TOP_K='$TOP_K' DOC_BATCH_SIZE='$DOC_BATCH_SIZE' \
SAE_DOC_BATCH_SIZE='$SAE_DOC_BATCH_SIZE' QUERY_BATCH_SIZE='$QUERY_BATCH_SIZE' \
DEVICE='$DEVICE' FORCE='$FORCE' PPLX_MODEL_ID='$PPLX_MODEL_ID' \
EMBED_QUERY_BATCH_SIZE='$EMBED_QUERY_BATCH_SIZE' \
PPLX_MAX_SEQ_LENGTH='$PPLX_MAX_SEQ_LENGTH' \
PPLX_MAX_TEXT_CHARS='$PPLX_MAX_TEXT_CHARS' \
bash '$RUN_SCRIPT' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG; run=$RUNS_ROOT/$RUN_NAME"
REMOTE
