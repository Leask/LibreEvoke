#!/usr/bin/env bash

set -euo pipefail

# Prepare the E3 candidate_k=192 surface for the RLT-SAE v1 small Stage-B
# canary. This intentionally keeps the original C6 official dense-miss source
# family, but reruns full-corpus rankings at top300 before materializing 192
# candidate rows. Reusing the existing top100 rankings would silently drop many
# rows at candidate_k=192.

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-/home/huoju/Work/II-42-dev}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

SOURCE_SURFACE_ROOT="${SOURCE_SURFACE_ROOT:-$RUNS_ROOT/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-official-surfaces}"
RUN_NAME="${RUN_NAME:-ii42-rlt-sae-v1-small-e3-candidate192-c6surface-v1}"
SURFACE_ROOT="${SURFACE_ROOT:-$RUNS_ROOT/$RUN_NAME-surfaces}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"

CHECKPOINT="${CHECKPOINT:-$RUNS_ROOT/bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt}"
BM25_CACHE_ROOT="${BM25_CACHE_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"

SESSION="${SESSION:-ii42_rlt_sae_v1_small_e3_candidate192_surface_prep_v1}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"
HOST_SCRIPT="${HOST_SCRIPT:-$LOG_ROOT/$SESSION.host.sh}"
CONTAINER_PREFIX="${CONTAINER_PREFIX:-$SESSION}"

TOP_K="${TOP_K:-300}"
CANDIDATE_K="${CANDIDATE_K:-192}"
SOURCE_TOP_K="${SOURCE_TOP_K:-300}"
DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-2048}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SPARSE_SEARCH_BATCH_SIZE="${SPARSE_SEARCH_BATCH_SIZE:-256}"
FORCE="${FORCE:-0}"

if [ ! -f "$CHECKPOINT" ]; then
    echo "missing source checkpoint: $CHECKPOINT" >&2
    exit 1
fi
if [ ! -d "$SOURCE_SURFACE_ROOT" ]; then
    echo "missing source surface root: $SOURCE_SURFACE_ROOT" >&2
    exit 1
fi
if [ ! -d "$DIFFSAE_DIR/src/diffsae" ]; then
    echo "missing diffsae source: $DIFFSAE_DIR/src/diffsae" >&2
    exit 1
fi

mkdir -p "$LOG_ROOT"

if tmux has-session -t "$SESSION" >/dev/null 2>&1; then
    echo "tmux session already exists: $SESSION" >&2
    echo "log=$LOG" >&2
    exit 1
fi

cat >"$HOST_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail

export REMOTE_ROOT="$REMOTE_ROOT"
export REPO_DIR="$REPO_DIR"
export DIFFSAE_DIR="$DIFFSAE_DIR"
export RUNS_ROOT="$RUNS_ROOT"
export SOURCE_SURFACE_ROOT="$SOURCE_SURFACE_ROOT"
export RUN_NAME="$RUN_NAME"
export SURFACE_ROOT="$SURFACE_ROOT"
export TRAIN_ROWS="$TRAIN_ROWS"
export EVAL_ROWS="$EVAL_ROWS"
export CHECKPOINT="$CHECKPOINT"
export BM25_CACHE_ROOT="$BM25_CACHE_ROOT"
export IMAGE="$IMAGE"
export SESSION="$SESSION"
export CONTAINER_PREFIX="$CONTAINER_PREFIX"
export TOP_K="$TOP_K"
export CANDIDATE_K="$CANDIDATE_K"
export SOURCE_TOP_K="$SOURCE_TOP_K"
export DOC_ACTIVE_K="$DOC_ACTIVE_K"
export QUERY_ACTIVE_K="$QUERY_ACTIVE_K"
export MAX_DF_RATIO="$MAX_DF_RATIO"
export DOC_BATCH_SIZE="$DOC_BATCH_SIZE"
export QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE"
export SPARSE_SEARCH_BATCH_SIZE="$SPARSE_SEARCH_BATCH_SIZE"
export FORCE="$FORCE"

cd "$REPO_DIR"
mkdir -p "$SURFACE_ROOT"

run_surface() {
    local split_dir="\$1"
    local surface_name="\$2"
    local dataset="\$3"
    local qrel_split="\$4"
    local stage_split="\$5"
    local source_root="\$SOURCE_SURFACE_ROOT/\$split_dir/\$surface_name"
    local out_root="\$SURFACE_ROOT/\$split_dir/\$surface_name"
    local ranking_json="\$out_root/stageb-rankings/m110_full_corpus_index_eval.json"
    local ranking_rows="\$out_root/stageb-rankings/m110_full_corpus_rankings.jsonl"
    local candidate_rows="\$out_root/candidate-rows/candidate_rows.jsonl"
    local bm25_cache="\$BM25_CACHE_ROOT/\$dataset/bm25_index_cache.pkl"

    for required in documents.jsonl queries.jsonl quality_qrels.json; do
        if [ ! -s "\$source_root/\$required" ]; then
            echo "missing source surface file: \$source_root/\$required" >&2
            exit 1
        fi
    done
    if [ ! -s "\$bm25_cache" ]; then
        echo "missing BM25 cache: \$bm25_cache" >&2
        exit 1
    fi

    if [ "\$FORCE" = "1" ] && [ -d "\$out_root" ]; then
        mv "\$out_root" "\$out_root.backup.\$(date +%Y%m%d-%H%M%S)"
    fi
    if [ "\$FORCE" != "1" ] && [ -s "\$ranking_json" ] && [ -s "\$ranking_rows" ] && [ -s "\$candidate_rows" ]; then
        echo "== \$(date -Is) skip completed \$split_dir/\$surface_name =="
        return
    fi

    mkdir -p "\$out_root/stageb-rankings"
    local safe="\${split_dir}_\${surface_name}"
    safe="\${safe//[^A-Za-z0-9_]/_}"
    local container="\${CONTAINER_PREFIX}_\${safe}"
    docker rm -f "\$container" >/dev/null 2>&1 || true
    echo "== \$(date -Is) start rankings+rows \$split_dir/\$surface_name =="
    docker run --rm \\
        --name "\$container" \\
        --gpus all \\
        --ipc=host \\
        --shm-size 8g \\
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
        -v "\$REPO_DIR":/workspace \\
        -v "\$DIFFSAE_DIR":/diffsae-codex \\
        -v "\$REMOTE_ROOT":"\$REMOTE_ROOT" \\
        -w /workspace \\
        "\$IMAGE" \\
        bash -lc "
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py '\$CHECKPOINT'
)
python3 scripts/research_sae_m110_full_corpus_index_eval.py \\
    --corpus-root '\$source_root' \\
    --checkpoint '\$CHECKPOINT' \\
    --output-dir '\$out_root/stageb-rankings' \\
    --write-rankings \\
    --bm25-cache '\$bm25_cache' \\
    --score-fusion-sae-weight \"\\\$SAE_WEIGHT\" \\
    --score-fusion-bm25-weight \"\\\$BM25_WEIGHT\" \\
    --score-fusion-dense-weight 1.0 \\
    --doc-active-k '\$DOC_ACTIVE_K' \\
    --query-active-k '\$QUERY_ACTIVE_K' \\
    --max-df-ratio '\$MAX_DF_RATIO' \\
    --top-k '\$TOP_K' \\
    --query-batch-size '\$QUERY_BATCH_SIZE' \\
    --doc-batch-size '\$DOC_BATCH_SIZE' \\
    --sparse-search-batch-size '\$SPARSE_SEARCH_BATCH_SIZE' \\
    --device cuda
python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \\
    --embedding-root '\$source_root' \\
    --rankings '\$ranking_rows' \\
    --output-root '\$out_root/candidate-rows' \\
    --candidate-k '\$CANDIDATE_K' \\
    --source-top-k '\$SOURCE_TOP_K' \\
    --split '\$stage_split' \\
    --source-family '\$RUN_NAME:\$dataset:\$qrel_split' \\
    --teacher-dense-weight 0.8 \\
    --teacher-fusion-rank-weight 0.75 \\
    --teacher-bm25-rank-weight 0.05 \\
    --teacher-bm25-sae-rank-weight 0.15 \\
    --teacher-sae-rank-weight 0.1 \\
    --keep-hard-negative-order \\
    --row-weight-bm25-sae-hit 0.45 \\
    --row-weight-dense-miss 4.0 \\
    --row-weight-score-low 2.5 \\
    --row-weight-not-retrieved 1.5
"
    echo "== \$(date -Is) done rankings+rows \$split_dir/\$surface_name =="
}

run_surface train fiqa_train fiqa train train
run_surface train nfcorpus_train nfcorpus train train
run_surface train scifact_train scifact train train
run_surface validation fiqa_dev fiqa dev validation
run_surface validation nfcorpus_dev nfcorpus dev validation
run_surface validation quora_dev quora dev validation

if [ "\$FORCE" = "1" ]; then
    for merged_root in "\$TRAIN_ROWS" "\$EVAL_ROWS"; do
        if [ -d "\$merged_root" ]; then
            mv "\$merged_root" "\$merged_root.backup.\$(date +%Y%m%d-%H%M%S)"
        fi
    done
fi

if [ "\$FORCE" != "1" ] && [ -s "\$TRAIN_ROWS/candidate_rows.jsonl" ] && [ -s "\$EVAL_ROWS/candidate_rows.jsonl" ]; then
    echo "== \$(date -Is) skip merge; merged roots already exist =="
else
    python3 scripts/research_sae_merge_candidate_rows.py \\
        --input-root "\$SURFACE_ROOT/train/fiqa_train/candidate-rows" \\
        --input-root "\$SURFACE_ROOT/train/nfcorpus_train/candidate-rows" \\
        --input-root "\$SURFACE_ROOT/train/scifact_train/candidate-rows" \\
        --output-root "\$TRAIN_ROWS" \\
        --corpus-root "\$SURFACE_ROOT/unused-corpus-root" \\
        --source-prefix "\$RUN_NAME:train" \\
        --split train \\
        --write-filtered-corpus
    python3 scripts/research_sae_merge_candidate_rows.py \\
        --input-root "\$SURFACE_ROOT/validation/fiqa_dev/candidate-rows" \\
        --input-root "\$SURFACE_ROOT/validation/nfcorpus_dev/candidate-rows" \\
        --input-root "\$SURFACE_ROOT/validation/quora_dev/candidate-rows" \\
        --output-root "\$EVAL_ROWS" \\
        --corpus-root "\$SURFACE_ROOT/unused-corpus-root" \\
        --source-prefix "\$RUN_NAME:validation" \\
        --split validation \\
        --write-filtered-corpus
fi

python3 - <<'PY'
import json
import os
from pathlib import Path

candidate_k = int(os.environ['CANDIDATE_K'])
for root_text in (os.environ['TRAIN_ROWS'], os.environ['EVAL_ROWS']):
    root = Path(root_text)
    total = 0
    short = 0
    no_positive = 0
    with (root / 'candidate_rows.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            total += 1
            if len(row.get('candidate_doc_ids') or []) < candidate_k:
                short += 1
            if not any(float(value) > 0.0 for value in row.get('labels') or []):
                no_positive += 1
    print(f'[e3_surface_prep] {root} rows={total} short={short} no_positive={no_positive}')
    if short or no_positive:
        raise SystemExit(f'invalid merged candidate rows: {root}')
PY

echo "== \$(date -Is) E3 candidate_k=\$CANDIDATE_K surface prep complete =="
echo "train_rows=\$TRAIN_ROWS"
echo "eval_rows=\$EVAL_ROWS"
EOF

chmod +x "$HOST_SCRIPT"
tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"

echo "started $SESSION"
echo "log=$LOG"
echo "host_script=$HOST_SCRIPT"
echo "surface_root=$SURFACE_ROOT"
echo "train_rows=$TRAIN_ROWS"
echo "eval_rows=$EVAL_ROWS"
