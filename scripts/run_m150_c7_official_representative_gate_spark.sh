#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-huoju@100.123.2.95}
REMOTE_ROOT=${REMOTE_ROOT:-/home/huoju/leask}
REPO_DIR=${REPO_DIR:-$REMOTE_ROOT/ii42_sae}
DIFFSAE_DIR=${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}
RUNS_ROOT=${RUNS_ROOT:-$REMOTE_ROOT/runs}
DATA_ROOT=${DATA_ROOT:-$REMOTE_ROOT/data}
IMAGE=${IMAGE:-leask/ii42-sae:pytorch26.03}

RUN_NAME=${RUN_NAME:-bm25sae-m150-a1-c7-official-gate-v1}
SESSION=${SESSION:-m150_c7_official_gate}
CONTAINER_PREFIX=${CONTAINER_PREFIX:-m150_c7_official_gate}
LOG=${LOG:-$REMOTE_ROOT/logs/${RUN_NAME}.log}
BEIR_ROOT=${BEIR_ROOT:-$DATA_ROOT/beir_official}
M150_DOC_ROOT=${M150_DOC_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}
CHECKPOINT=${CHECKPOINT:-$RUNS_ROOT/bm25sae-m150-a1-c6-official-dense-miss-v1/bm25sae_stageb_best.pt}

SPLIT_NAME=${SPLIT_NAME:-all-test}
DATASETS=${DATASETS:-fiqa scidocs cqadupstack trec-covid msmarco}
DATASETS_CSV=${DATASETS// /,}
PPLX_MODEL_ID=${PPLX_MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}
QUERY_BATCH_SIZE=${QUERY_BATCH_SIZE:-64}
PPLX_MAX_SEQ_LENGTH=${PPLX_MAX_SEQ_LENGTH:-0}
PPLX_MAX_TEXT_CHARS=${PPLX_MAX_TEXT_CHARS:-0}
EVAL_DOC_BATCH_SIZE=${EVAL_DOC_BATCH_SIZE:-2048}
EVAL_QUERY_BATCH_SIZE=${EVAL_QUERY_BATCH_SIZE:-64}
DOC_ACTIVE_K=${DOC_ACTIVE_K:-96}
QUERY_ACTIVE_K=${QUERY_ACTIVE_K:-96}
MAX_DF_RATIO=${MAX_DF_RATIO:-0.12}
MAX_EVAL_QUERIES=${MAX_EVAL_QUERIES:-0}
QUERY_SAMPLE_SEED=${QUERY_SAMPLE_SEED:-1507}
BM25_SAE_FIXED_POLICIES=${BM25_SAE_FIXED_POLICIES:-"fixed_balanced_residual_w0.5_bm25top100:residual:0.5:100,fixed_recall_excess_w0.3_bm25top100:excess:0.3:100,fixed_r20_residual_w0.75_bm25top50:residual:0.75:50"}

ssh "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    DIFFSAE_DIR="$DIFFSAE_DIR" \
    RUNS_ROOT="$RUNS_ROOT" \
    BEIR_ROOT="$BEIR_ROOT" \
    M150_DOC_ROOT="$M150_DOC_ROOT" \
    CHECKPOINT="$CHECKPOINT" \
    RUN_NAME="$RUN_NAME" \
    SESSION="$SESSION" \
    CONTAINER_PREFIX="$CONTAINER_PREFIX" \
    LOG="$LOG" \
    IMAGE="$IMAGE" \
    SPLIT_NAME="$SPLIT_NAME" \
    DATASETS_CSV="$DATASETS_CSV" \
    PPLX_MODEL_ID="$PPLX_MODEL_ID" \
    QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    PPLX_MAX_SEQ_LENGTH="$PPLX_MAX_SEQ_LENGTH" \
    PPLX_MAX_TEXT_CHARS="$PPLX_MAX_TEXT_CHARS" \
    EVAL_DOC_BATCH_SIZE="$EVAL_DOC_BATCH_SIZE" \
    EVAL_QUERY_BATCH_SIZE="$EVAL_QUERY_BATCH_SIZE" \
    DOC_ACTIVE_K="$DOC_ACTIVE_K" \
    QUERY_ACTIVE_K="$QUERY_ACTIVE_K" \
    MAX_DF_RATIO="$MAX_DF_RATIO" \
    MAX_EVAL_QUERIES="$MAX_EVAL_QUERIES" \
    QUERY_SAMPLE_SEED="$QUERY_SAMPLE_SEED" \
    BM25_SAE_FIXED_POLICIES="$BM25_SAE_FIXED_POLICIES" \
    bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$REMOTE_ROOT/logs" "$REMOTE_ROOT/tmp" "$REMOTE_ROOT/hf-cache"
RUN_SCRIPT="$REMOTE_ROOT/tmp/${SESSION}.sh"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true

cat > "$RUN_SCRIPT" <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$REPO_DIR/scripts:$DIFFSAE_DIR/src"

IFS=, read -r -a DATASET_LIST <<< "$DATASETS_CSV"
for DATASET in "${DATASET_LIST[@]}"; do
    echo "== $(date -Is) start $DATASET =="
    WORK_ROOT="$RUNS_ROOT/$RUN_NAME/$SPLIT_NAME/$DATASET"
    REUSE_DOCS_FROM="$M150_DOC_ROOT/$DATASET"
    QREL_DOC_ID_PREFIX="beir15:$DATASET:d:"
    CONTAINER="${CONTAINER_PREFIX}_${SPLIT_NAME}_${DATASET}"
    docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

    prepare_args=(
        --beir-root "$BEIR_ROOT"
        --dataset "$DATASET"
        --output-root "$WORK_ROOT"
        --split-name "$SPLIT_NAME"
        --qrel-doc-id-prefix "$QREL_DOC_ID_PREFIX"
    )
    if [ "$MAX_EVAL_QUERIES" -gt 0 ]; then
        prepare_args+=(
            --max-eval-queries "$MAX_EVAL_QUERIES"
            --query-sample-seed "$QUERY_SAMPLE_SEED"
        )
    fi
    python3 "$REPO_DIR/scripts/research_sae_prepare_official_beir_dataset.py" \
        "${prepare_args[@]}"

    if [ -f "$REUSE_DOCS_FROM/documents.jsonl" ]; then
        ln -f "$REUSE_DOCS_FROM/documents.jsonl" "$WORK_ROOT/documents.jsonl" \
            || ln -sf "$REUSE_DOCS_FROM/documents.jsonl" "$WORK_ROOT/documents.jsonl"
    else
        echo "missing reusable documents for $DATASET: $REUSE_DOCS_FROM" >&2
        exit 1
    fi
    if [ -f "$REUSE_DOCS_FROM/bm25_index_cache.pkl" ]; then
        ln -f "$REUSE_DOCS_FROM/bm25_index_cache.pkl" \
            "$WORK_ROOT/bm25_index_cache.pkl" \
            || ln -sf "$REUSE_DOCS_FROM/bm25_index_cache.pkl" \
                "$WORK_ROOT/bm25_index_cache.pkl"
    fi

    docker run --rm \
        --name "$CONTAINER" \
        --gpus all \
        --shm-size 8g \
        -e "HF_HOME=$REMOTE_ROOT/hf-cache" \
        -e "HF_HUB_CACHE=$REMOTE_ROOT/hf-cache/hub" \
        -e "TRANSFORMERS_CACHE=$REMOTE_ROOT/hf-cache/transformers" \
        -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" \
        -v "$REPO_DIR:/workspace" \
        -v "$DIFFSAE_DIR:/diffsae-codex" \
        -v "$REMOTE_ROOT:$REMOTE_ROOT" \
        -w /workspace \
        "$IMAGE" \
        bash -lc "
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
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
read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py '$CHECKPOINT'
)
fixed_policy_args=()
IFS=, read -r -a FIXED_POLICY_VALUES <<< "$BM25_SAE_FIXED_POLICIES"
for policy in "\${FIXED_POLICY_VALUES[@]}"; do
    fixed_policy_args+=(--bm25-sae-fixed-policy "\$policy")
done
python3 scripts/research_sae_m110_full_corpus_index_eval.py \
    --corpus-root '$WORK_ROOT' \
    --checkpoint '$CHECKPOINT' \
    --output-dir '$WORK_ROOT/eval' \
    --write-rankings \
    --bm25-cache '$WORK_ROOT/bm25_index_cache.pkl' \
    --score-fusion-sae-weight \"\$SAE_WEIGHT\" \
    --score-fusion-bm25-weight \"\$BM25_WEIGHT\" \
    --doc-active-k '$DOC_ACTIVE_K' \
    --query-active-k '$QUERY_ACTIVE_K' \
    --max-df-ratio '$MAX_DF_RATIO' \
    --query-batch-size '$EVAL_QUERY_BATCH_SIZE' \
    --doc-batch-size '$EVAL_DOC_BATCH_SIZE' \
    --device cuda \
    "\${fixed_policy_args[@]}"
"
    echo "== $(date -Is) done $DATASET =="
done
SCRIPT

chmod +x "$RUN_SCRIPT"
tmux new-session -d -s "$SESSION" \
    "env REMOTE_ROOT='$REMOTE_ROOT' REPO_DIR='$REPO_DIR' \
DIFFSAE_DIR='$DIFFSAE_DIR' RUNS_ROOT='$RUNS_ROOT' \
BEIR_ROOT='$BEIR_ROOT' M150_DOC_ROOT='$M150_DOC_ROOT' \
CHECKPOINT='$CHECKPOINT' RUN_NAME='$RUN_NAME' IMAGE='$IMAGE' \
SPLIT_NAME='$SPLIT_NAME' DATASETS_CSV='$DATASETS_CSV' \
CONTAINER_PREFIX='$CONTAINER_PREFIX' PPLX_MODEL_ID='$PPLX_MODEL_ID' \
QUERY_BATCH_SIZE='$QUERY_BATCH_SIZE' \
PPLX_MAX_SEQ_LENGTH='$PPLX_MAX_SEQ_LENGTH' \
PPLX_MAX_TEXT_CHARS='$PPLX_MAX_TEXT_CHARS' \
EVAL_DOC_BATCH_SIZE='$EVAL_DOC_BATCH_SIZE' \
EVAL_QUERY_BATCH_SIZE='$EVAL_QUERY_BATCH_SIZE' \
DOC_ACTIVE_K='$DOC_ACTIVE_K' QUERY_ACTIVE_K='$QUERY_ACTIVE_K' \
MAX_DF_RATIO='$MAX_DF_RATIO' MAX_EVAL_QUERIES='$MAX_EVAL_QUERIES' \
QUERY_SAMPLE_SEED='$QUERY_SAMPLE_SEED' \
BM25_SAE_FIXED_POLICIES='$BM25_SAE_FIXED_POLICIES' \
bash '$RUN_SCRIPT' 2>&1 | tee '$LOG'"

echo "started $SESSION; log=$LOG; run=$RUNS_ROOT/$RUN_NAME"
REMOTE
