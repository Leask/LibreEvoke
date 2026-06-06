#!/usr/bin/env bash

set -euo pipefail

# Build local M160A P1 hard-row v2 candidate surfaces.
#
# This intentionally excludes final-test material:
# - no qrels/test.tsv in train/eval stream specs
# - no trec-covid rows, because local trec-covid only has test qrels
#
# Run long builds in tmux, e.g.
#   tmux new-session -d -s ii42_m160a_p1_hardrows_v2_local \
#     "cd /home/huoju/Work/II-42-dev && bash scripts/run_ii42_m160a_p1_hardrows_v2_local.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$WORKSPACE}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
DATA_ROOT="${DATA_ROOT:-$REMOTE_ROOT/data}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
BASE_RUN="${BASE_RUN:-ii42-m160a-stageb-direct-c6-official-dense-miss-v1}"
BASE_TRAIN_ROOTS="${BASE_TRAIN_ROOTS:-$RUNS_ROOT/$BASE_RUN-candidate-rows}"
BASE_EVAL_ROOTS="${BASE_EVAL_ROOTS:-$RUNS_ROOT/$BASE_RUN-eval-candidate-rows}"

RUN_NAME="${RUN_NAME:-ii42-m160a-p1-hardrows-v2}"
SESSION="${SESSION:-ii42_m160a_p1_hardrows_v2_local}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"
SURFACE_ROOT="${SURFACE_ROOT:-$RUNS_ROOT/$RUN_NAME-surfaces}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
PREFLIGHT_ROOT="${PREFLIGHT_ROOT:-$RUNS_ROOT/$RUN_NAME-preflight}"

INIT_CHECKPOINT="${INIT_CHECKPOINT:-$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt}"

STREAM_ROW_BUILDER="${STREAM_ROW_BUILDER:-scripts/research_sae_build_streaming_bm25_dense_qrels_rows.py}"
STREAM_BUILDER_DEVICE="${STREAM_BUILDER_DEVICE:-cuda}"
STREAM_TRAIN_SPECS="${STREAM_TRAIN_SPECS:-fiqa:train:0,nfcorpus:train:0,scifact:train:0}"
STREAM_EVAL_SPECS="${STREAM_EVAL_SPECS:-fiqa:dev:0,nfcorpus:dev:0,quora:dev:0}"

CANDIDATE_K="${CANDIDATE_K:-160}"
DENSE_TOP_K="${DENSE_TOP_K:-500}"
BM25_TOP_K="${BM25_TOP_K:-500}"
SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-0.30}"

BUILDER_TEACHER_DENSE_WEIGHT="${BUILDER_TEACHER_DENSE_WEIGHT:-0.80}"
BUILDER_TEACHER_FUSION_RANK_WEIGHT="${BUILDER_TEACHER_FUSION_RANK_WEIGHT:-0.75}"
BUILDER_TEACHER_BM25_RANK_WEIGHT="${BUILDER_TEACHER_BM25_RANK_WEIGHT:-0.05}"
BUILDER_ROW_WEIGHT_BM25_HIT="${BUILDER_ROW_WEIGHT_BM25_HIT:-0.20}"
BUILDER_ROW_WEIGHT_DENSE_HIT="${BUILDER_ROW_WEIGHT_DENSE_HIT:-6.0}"
BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="${BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE:-6.0}"
BUILDER_ROW_WEIGHT_SCORE_LOW="${BUILDER_ROW_WEIGHT_SCORE_LOW:-5.0}"
BUILDER_ROW_WEIGHT_NOT_RETRIEVED="${BUILDER_ROW_WEIGHT_NOT_RETRIEVED:-6.0}"

REUSE_STREAM_ROWS="${REUSE_STREAM_ROWS:-0}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME" "$SURFACE_ROOT" "$PREFLIGHT_ROOT"

cat <<CONFIG
P1 hardrows v2 build
  run_name=$RUN_NAME
  train_specs=$STREAM_TRAIN_SPECS
  eval_specs=$STREAM_EVAL_SPECS
  train_rows=$TRAIN_ROWS
  eval_rows=$EVAL_ROWS
  surface_root=$SURFACE_ROOT
  log=$LOG
  test_policy=no qrels/test.tsv, no trec-covid
CONFIG

if [[ "$DRY_RUN" == "1" ]]; then
    exit 0
fi

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

docker run --rm \
    -i \
    --name "$CONTAINER" \
    --gpus all \
    --ipc=host \
    --shm-size 8g \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -e HOME=/container-home \
    -e RUN_NAME="$RUN_NAME" \
    -e BEIR_ROOT="$BEIR_ROOT" \
    -e MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \
    -e BASE_TRAIN_ROOTS="$BASE_TRAIN_ROOTS" \
    -e BASE_EVAL_ROOTS="$BASE_EVAL_ROOTS" \
    -e SURFACE_ROOT="$SURFACE_ROOT" \
    -e TRAIN_ROWS="$TRAIN_ROWS" \
    -e EVAL_ROWS="$EVAL_ROWS" \
    -e PREFLIGHT_ROOT="$PREFLIGHT_ROOT" \
    -e INIT_CHECKPOINT="$INIT_CHECKPOINT" \
    -e STREAM_ROW_BUILDER="$STREAM_ROW_BUILDER" \
    -e STREAM_BUILDER_DEVICE="$STREAM_BUILDER_DEVICE" \
    -e STREAM_TRAIN_SPECS="$STREAM_TRAIN_SPECS" \
    -e STREAM_EVAL_SPECS="$STREAM_EVAL_SPECS" \
    -e CANDIDATE_K="$CANDIDATE_K" \
    -e DENSE_TOP_K="$DENSE_TOP_K" \
    -e BM25_TOP_K="$BM25_TOP_K" \
    -e SOURCE_TOP_K="$SOURCE_TOP_K" \
    -e DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
    -e QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    -e BM25_MAX_DF_RATIO="$BM25_MAX_DF_RATIO" \
    -e BUILDER_TEACHER_DENSE_WEIGHT="$BUILDER_TEACHER_DENSE_WEIGHT" \
    -e BUILDER_TEACHER_FUSION_RANK_WEIGHT="$BUILDER_TEACHER_FUSION_RANK_WEIGHT" \
    -e BUILDER_TEACHER_BM25_RANK_WEIGHT="$BUILDER_TEACHER_BM25_RANK_WEIGHT" \
    -e BUILDER_ROW_WEIGHT_BM25_HIT="$BUILDER_ROW_WEIGHT_BM25_HIT" \
    -e BUILDER_ROW_WEIGHT_DENSE_HIT="$BUILDER_ROW_WEIGHT_DENSE_HIT" \
    -e BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE" \
    -e BUILDER_ROW_WEIGHT_SCORE_LOW="$BUILDER_ROW_WEIGHT_SCORE_LOW" \
    -e BUILDER_ROW_WEIGHT_NOT_RETRIEVED="$BUILDER_ROW_WEIGHT_NOT_RETRIEVED" \
    -e REUSE_STREAM_ROWS="$REUSE_STREAM_ROWS" \
    -v "$CONTAINER_HOME":/container-home \
    -v "$REPO_DIR":/workspace \
    -v "$DIFFSAE_DIR":/diffsae-codex \
    -v "$REMOTE_ROOT":"$REMOTE_ROOT" \
    -w /workspace \
    "$IMAGE" \
    bash -s 2>&1 <<'CONTAINER_SCRIPT' | tee "$LOG"
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

reject_test_spec() {
    local specs="$1"
    IFS=',' read -ra items <<< "$specs"
    for item in "${items[@]}"; do
        [[ -z "$item" ]] && continue
        IFS=':' read -r dataset split_text _max_queries <<< "$item"
        if [[ "$dataset" == "trec-covid" ]]; then
            echo "Refusing to use trec-covid in P1 hardrows v2: $item" >&2
            exit 2
        fi
        IFS='+' read -ra splits <<< "$split_text"
        for split in "${splits[@]}"; do
            if [[ "$split" == "test" ]]; then
                echo "Refusing to use qrels/test.tsv in P1 hardrows v2: $item" >&2
                exit 2
            fi
        done
    done
}

split_roots() {
    local raw="$1"
    local -n output_array="$2"
    IFS=',' read -ra roots <<< "$raw"
    for root in "${roots[@]}"; do
        [[ -z "$root" ]] && continue
        output_array+=(--input-root "$root")
    done
}

build_stream_rows() {
    local specs="$1"
    local split_name="$2"
    local -n output_array="$3"
    IFS=',' read -ra items <<< "$specs"
    for item in "${items[@]}"; do
        [[ -z "$item" ]] && continue
        IFS=':' read -r dataset split_text max_queries <<< "$item"
        local safe="${dataset}_${split_text//+/_}"
        local out="$SURFACE_ROOT/$split_name/${safe}_stream-bm25-dense"
        if [[ "$REUSE_STREAM_ROWS" != "1" ]]; then
            rm -rf "$out"
            mkdir -p "$out"
            builder_args=(
                python3 "$STREAM_ROW_BUILDER"
                --beir-root "$BEIR_ROOT"
                --materialized-root "$MATERIALIZED_ROOT"
                --dataset "$dataset"
                --output-root "$out"
                --candidate-k "$CANDIDATE_K"
                --dense-top-k "$DENSE_TOP_K"
                --bm25-top-k "$BM25_TOP_K"
                --source-top-k "$SOURCE_TOP_K"
                --doc-batch-size "$DOC_BATCH_SIZE"
                --query-batch-size "$QUERY_BATCH_SIZE"
                --device "$STREAM_BUILDER_DEVICE"
                --split "$split_name"
                --source-family "$RUN_NAME:$split_name:$dataset:$split_text"
                --bm25-max-df-ratio "$BM25_MAX_DF_RATIO"
                --teacher-dense-weight "$BUILDER_TEACHER_DENSE_WEIGHT"
                --teacher-fusion-rank-weight "$BUILDER_TEACHER_FUSION_RANK_WEIGHT"
                --teacher-bm25-rank-weight "$BUILDER_TEACHER_BM25_RANK_WEIGHT"
                --row-weight-bm25-hit "$BUILDER_ROW_WEIGHT_BM25_HIT"
                --row-weight-dense-hit "$BUILDER_ROW_WEIGHT_DENSE_HIT"
                --row-weight-bm25-false-positive "$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE"
                --row-weight-score-low "$BUILDER_ROW_WEIGHT_SCORE_LOW"
                --row-weight-not-retrieved "$BUILDER_ROW_WEIGHT_NOT_RETRIEVED"
            )
            if [[ "$max_queries" != "0" ]]; then
                builder_args+=(--max-queries "$max_queries")
            fi
            IFS='+' read -ra splits <<< "$split_text"
            for qrel_split in "${splits[@]}"; do
                builder_args+=(--qrel-split "$qrel_split")
            done
            echo "[p1-hardrows-v2] building $split_name $dataset:$split_text"
            "${builder_args[@]}"
        else
            echo "[p1-hardrows-v2] reusing $out"
        fi
        output_array+=(--input-root "$out")
    done
}

reject_test_spec "$STREAM_TRAIN_SPECS"
reject_test_spec "$STREAM_EVAL_SPECS"

train_inputs=()
eval_inputs=()
split_roots "$BASE_TRAIN_ROOTS" train_inputs
split_roots "$BASE_EVAL_ROOTS" eval_inputs
build_stream_rows "$STREAM_TRAIN_SPECS" train train_inputs
build_stream_rows "$STREAM_EVAL_SPECS" validation eval_inputs

rm -rf "$TRAIN_ROWS" "$EVAL_ROWS"
python3 scripts/research_sae_merge_candidate_rows.py \
    "${train_inputs[@]}" \
    --output-root "$TRAIN_ROWS" \
    --corpus-root "$SURFACE_ROOT/unused" \
    --source-prefix "$RUN_NAME:train" \
    --split train \
    --candidate-k "$CANDIDATE_K" \
    --write-filtered-corpus
python3 scripts/research_sae_merge_candidate_rows.py \
    "${eval_inputs[@]}" \
    --output-root "$EVAL_ROWS" \
    --corpus-root "$SURFACE_ROOT/unused" \
    --source-prefix "$RUN_NAME:validation" \
    --split validation \
    --candidate-k "$CANDIDATE_K" \
    --write-filtered-corpus

python3 scripts/research_sae_stageb_preflight.py \
    --checkpoint "$INIT_CHECKPOINT" \
    --materialized-root "$MATERIALIZED_ROOT" \
    --beir-root "$BEIR_ROOT" \
    --expected-dim 1024 \
    --expected-features 16384 \
    --candidate-k "$CANDIDATE_K" \
    --stream-train-specs "$STREAM_TRAIN_SPECS" \
    --stream-eval-specs "$STREAM_EVAL_SPECS" \
    --candidate-root "$TRAIN_ROWS" \
    --candidate-root "$EVAL_ROWS" \
    --require-bm25-scores \
    --output "$PREFLIGHT_ROOT/p1_hardrows_v2_preflight.json"

python3 - <<'PY'
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

def read_rows(path: Path):
    with (path / 'candidate_rows.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)

def summarize(path: Path):
    categories = Counter()
    families = Counter()
    qids = set()
    weights = defaultdict(float)
    rows = 0
    labels = 0
    for row in read_rows(path):
        rows += 1
        category = str(row.get('row_category') or 'unknown')
        family = str(row.get('source_family') or 'unknown')
        categories[category] += 1
        families[family] += 1
        qids.add(str(row.get('query_id')))
        weights[category] += float(row.get('row_weight') or 1.0)
        labels += sum(1 for value in row.get('labels', []) if float(value) > 0.0)
    hard_categories = {
        'bm25_hit_score_low',
        'candidate_hit_score_low',
        'dense_hit_bm25_false_positive',
        'dense_miss',
        'not_retrieved_by_controls',
    }
    return {
        'category_counts': dict(sorted(categories.items())),
        'family_counts': dict(sorted(families.items())),
        'hard_rows': sum(categories[name] for name in hard_categories),
        'label_count': labels,
        'query_count': len(qids),
        'rows': rows,
        'weight_sums': dict(sorted(weights.items())),
    }

payload = {
    'beir_root': os.environ['BEIR_ROOT'],
    'eval_rows': os.environ['EVAL_ROWS'],
    'eval_specs': os.environ['STREAM_EVAL_SPECS'],
    'excluded': {
        'qrels_test_tsv': True,
        'trec_covid': True,
    },
    'run_name': os.environ['RUN_NAME'],
    'train_rows': os.environ['TRAIN_ROWS'],
    'train_specs': os.environ['STREAM_TRAIN_SPECS'],
    'train_summary': summarize(Path(os.environ['TRAIN_ROWS'])),
    'eval_summary': summarize(Path(os.environ['EVAL_ROWS'])),
}
surface_root = Path(os.environ['SURFACE_ROOT'])
surface_root.mkdir(parents=True, exist_ok=True)
(surface_root / 'p1_hardrows_v2_manifest.json').write_text(
    json.dumps(payload, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps(payload, indent=2, sort_keys=True))
PY
CONTAINER_SCRIPT
