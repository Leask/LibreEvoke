#!/usr/bin/env bash

set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-spark-1}"
REMOTE_REPO="${REMOTE_REPO:-/home/huoju/leask/psql_bm25s_sae}"
REMOTE_USER_ROOT="${REMOTE_USER_ROOT:-/home/huoju/leask}"

RUN_NAME="${RUN_NAME:-ii42-m190-m150-fusionnorm-strictscale-v1}"
SESSION_NAME="${SESSION_NAME:-ii42_m190_m150_fusionnorm_strictscale_v1}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_USER_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_USER_ROOT/logs}"
JOB_ROOT="${JOB_ROOT:-$RUNS_ROOT/$RUN_NAME-job}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/ii42-m190-replay-actual-beir15-pplx1024}"
BEIR_ROOT="${BEIR_ROOT:-$REMOTE_USER_ROOT/data/beir_official}"
STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/ii42-m190-m150a1-replay-stagea-v1/bm25sae_stagea_best.pt}"
STAGE_A_SUMMARY="${STAGE_A_SUMMARY:-$RUNS_ROOT/ii42-m190-m150a1-replay-stagea-v1/bm25sae_stagea_summary.json}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-$REMOTE_USER_ROOT/diffsae-codex}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_USER_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_USER_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

CANDIDATE_K="${CANDIDATE_K:-80}"
SOURCE_TOP_K="${SOURCE_TOP_K:-100}"
DENSE_TOP_K="${DENSE_TOP_K:-100}"
BM25_TOP_K="${BM25_TOP_K:-100}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-128}"
BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-1.0}"

EXPECTED_TRAIN_ROWS="${EXPECTED_TRAIN_ROWS:-5620}"
EXPECTED_EVAL_ROWS="${EXPECTED_EVAL_ROWS:-886}"

# M190 Stage-B replays the M150 fusionnorm row scale. The exact historical
# m39/m60 rows are no longer available, so these specs build new non-test
# BEIR15 rows with the same candidate contract and total row counts.
TRAIN_SPECS="${TRAIN_SPECS:-fiqa:train:1800,nfcorpus:train:1100,scifact:train:0,dbpedia-entity:dev:67,fever:train:700,hotpotqa:train:700,msmarco:train:444}"
EVAL_SPECS="${EVAL_SPECS:-fiqa:dev:120,nfcorpus:dev:120,fever:dev:160,hotpotqa:dev:160,msmarco:dev:160,quora:dev:166}"

if [ ! -d .git ] || [ ! -d scripts ]; then
    echo 'run this script from the psql_bm25s_sae repository root' >&2
    exit 1
fi

rsync -az scripts/ "$REMOTE_HOST:$REMOTE_REPO/scripts/"
rsync -az \
    docs/research-reports/m0100-m0199/ii42-m190-canonical-m150-replay-plan.md \
    "$REMOTE_HOST:$REMOTE_REPO/ii42-m190-canonical-m150-replay-plan.md"

ssh "$REMOTE_HOST" \
    RUN_NAME="$RUN_NAME" \
    SESSION_NAME="$SESSION_NAME" \
    REMOTE_REPO="$REMOTE_REPO" \
    RUNS_ROOT="$RUNS_ROOT" \
    LOG_ROOT="$LOG_ROOT" \
    JOB_ROOT="$JOB_ROOT" \
    MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \
    BEIR_ROOT="$BEIR_ROOT" \
    STAGE_A_CKPT="$STAGE_A_CKPT" \
    STAGE_A_SUMMARY="$STAGE_A_SUMMARY" \
    DIFFSAE_ROOT="$DIFFSAE_ROOT" \
    CLEARML_ENV="$CLEARML_ENV" \
    CONTAINER_HOME="$CONTAINER_HOME" \
    IMAGE="$IMAGE" \
    CANDIDATE_K="$CANDIDATE_K" \
    SOURCE_TOP_K="$SOURCE_TOP_K" \
    DENSE_TOP_K="$DENSE_TOP_K" \
    BM25_TOP_K="$BM25_TOP_K" \
    DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
    QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    BM25_MAX_DF_RATIO="$BM25_MAX_DF_RATIO" \
    EXPECTED_TRAIN_ROWS="$EXPECTED_TRAIN_ROWS" \
    EXPECTED_EVAL_ROWS="$EXPECTED_EVAL_ROWS" \
    TRAIN_SPECS="$TRAIN_SPECS" \
    EVAL_SPECS="$EVAL_SPECS" \
    'bash -s' <<'REMOTE'
set -euo pipefail

mkdir -p "$LOG_ROOT" "$JOB_ROOT" "$CONTAINER_HOME"
LOG_PATH="$LOG_ROOT/$SESSION_NAME.log"
HOST_JOB="$JOB_ROOT/host_job.sh"
CONTAINER_JOB="$JOB_ROOT/container_stageb.sh"

cat >"$CONTAINER_JOB" <<'CONTAINER'
#!/usr/bin/env bash
set -euo pipefail

source /clearml_env.sh
export CLEARML_CONFIG_FILE=/container-home/clearml.conf
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
export PATH="$HOME/.local/bin:$PATH"

python3 -m pip install --quiet --user clearml

RUN_DIR="$RUNS_ROOT/$RUN_NAME"
ROW_ROOT="$RUNS_ROOT/$RUN_NAME-row-build"
TRAIN_ROWS="$RUNS_ROOT/$RUN_NAME-candidate-rows"
EVAL_ROWS="$RUNS_ROOT/$RUN_NAME-eval-candidate-rows"
PREFLIGHT_DIR="$RUNS_ROOT/$RUN_NAME-preflight"

backup_dir() {
    local path="$1"
    if [ -e "$path" ] || [ -L "$path" ]; then
        local backup="${path}.backup.$(date +%Y%m%d-%H%M%S)"
        echo "[m190-stageb] backup $path -> $backup"
        mv "$path" "$backup"
    fi
}

require_file() {
    local path="$1"
    if [ ! -f "$path" ]; then
        echo "[m190-stageb] missing file: $path" >&2
        exit 1
    fi
}

require_dir() {
    local path="$1"
    if [ ! -d "$path" ]; then
        echo "[m190-stageb] missing directory: $path" >&2
        exit 1
    fi
}

count_jsonl() {
    python3 - "$1" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
with path.open(encoding='utf-8') as handle:
    print(sum(1 for line in handle if line.strip()))
PY
}

sample_embedding_dim() {
    python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
with path.open(encoding='utf-8') as handle:
    for line in handle:
        if not line.strip():
            continue
        row = json.loads(line)
        emb = row.get('embedding') or row.get('vector')
        if emb:
            print(len(emb))
            raise SystemExit(0)
raise SystemExit('no embedding found')
PY
}

build_rows() {
    local split="$1"
    local specs="$2"
    local out_parent="$ROW_ROOT/$split"
    mkdir -p "$out_parent"

    IFS=',' read -r -a spec_array <<<"$specs"
    local roots=()
    for spec in "${spec_array[@]}"; do
        IFS=':' read -r dataset qrel_split max_queries <<<"$spec"
        local out_root="$out_parent/${dataset}_${qrel_split}_${max_queries}"
        roots+=("$out_root")
        if [ -f "$out_root/candidate_rows.jsonl" ]; then
            echo "[m190-stageb] reuse $out_root"
            continue
        fi
        echo "[m190-stageb] build dataset=$dataset split=$qrel_split max=$max_queries"
        python3 scripts/research_sae_build_streaming_bm25_dense_qrels_rows.py \
            --beir-root "$BEIR_ROOT" \
            --materialized-root "$MATERIALIZED_ROOT" \
            --dataset "$dataset" \
            --output-root "$out_root" \
            --qrel-split "$qrel_split" \
            --max-queries "$max_queries" \
            --candidate-k "$CANDIDATE_K" \
            --dense-top-k "$DENSE_TOP_K" \
            --bm25-top-k "$BM25_TOP_K" \
            --source-top-k "$SOURCE_TOP_K" \
            --doc-batch-size "$DOC_BATCH_SIZE" \
            --query-batch-size "$QUERY_BATCH_SIZE" \
            --device cuda \
            --seed 1901 \
            --split "$split" \
            --source-family "ii42_m190_stageb_${split}_${dataset}_${qrel_split}" \
            --bm25-max-df-ratio "$BM25_MAX_DF_RATIO" \
            --teacher-dense-weight 1.0 \
            --teacher-fusion-rank-weight 0.3 \
            --teacher-bm25-rank-weight 0.0 \
            --row-weight-default 1.0 \
            --row-weight-bm25-hit 1.0 \
            --row-weight-dense-hit 1.0 \
            --row-weight-bm25-false-positive 1.0 \
            --row-weight-score-low 1.0 \
            --row-weight-not-retrieved 1.0
    done

    local merged
    if [ "$split" = train ]; then
        merged="$TRAIN_ROWS"
    else
        merged="$EVAL_ROWS"
    fi
    backup_dir "$merged"
    local merge_args=()
    for root in "${roots[@]}"; do
        merge_args+=(--input-root "$root")
    done
    python3 scripts/research_sae_merge_candidate_rows.py \
        "${merge_args[@]}" \
        --output-root "$merged" \
        --corpus-root "$MATERIALIZED_ROOT" \
        --source-prefix "ii42_m190_stageb_$split" \
        --split "$split" \
        --write-filtered-corpus
}

require_file "$STAGE_A_CKPT"
require_file "$STAGE_A_SUMMARY"
require_dir "$MATERIALIZED_ROOT"
require_dir "$BEIR_ROOT"

python3 - "$STAGE_A_CKPT" <<'PY'
import sys
import torch

path = sys.argv[1]
payload = torch.load(path, map_location='cpu', weights_only=False)
config = payload.get('config') or {}
errors = []
if int(config.get('d_model', 1024)) != 1024:
    errors.append(f"d_model={config.get('d_model')}")
if int(config.get('n_features', 0)) != 16384:
    errors.append(f"n_features={config.get('n_features')}")
if int(config.get('feature_k', 0)) != 96:
    errors.append(f"feature_k={config.get('feature_k')}")
if errors:
    raise SystemExit('checkpoint config mismatch: ' + ', '.join(errors))
print('[m190-stageb] checkpoint config ok')
PY

for dataset in fiqa nfcorpus scifact msmarco fever hotpotqa quora dbpedia-entity; do
    doc_path="$MATERIALIZED_ROOT/$dataset/documents.jsonl"
    query_path="$MATERIALIZED_ROOT/$dataset/queries.jsonl"
    require_file "$doc_path"
    require_file "$query_path"
    doc_dim="$(sample_embedding_dim "$doc_path")"
    query_dim="$(sample_embedding_dim "$query_path")"
    if [ "$doc_dim" != 1024 ] || [ "$query_dim" != 1024 ]; then
        echo "[m190-stageb] dimension mismatch $dataset doc=$doc_dim query=$query_dim" >&2
        exit 1
    fi
done

mkdir -p "$ROW_ROOT" "$PREFLIGHT_DIR"
build_rows train "$TRAIN_SPECS"
build_rows validation "$EVAL_SPECS"

train_rows="$(count_jsonl "$TRAIN_ROWS/candidate_rows.jsonl")"
eval_rows="$(count_jsonl "$EVAL_ROWS/candidate_rows.jsonl")"
echo "[m190-stageb] merged train_rows=$train_rows eval_rows=$eval_rows"
if [ "$train_rows" != "$EXPECTED_TRAIN_ROWS" ]; then
    echo "[m190-stageb] train row mismatch: $train_rows != $EXPECTED_TRAIN_ROWS" >&2
    exit 1
fi
if [ "$eval_rows" != "$EXPECTED_EVAL_ROWS" ]; then
    echo "[m190-stageb] eval row mismatch: $eval_rows != $EXPECTED_EVAL_ROWS" >&2
    exit 1
fi

python3 scripts/research_sae_stageb_preflight.py \
    --checkpoint "$STAGE_A_CKPT" \
    --materialized-root "$MATERIALIZED_ROOT" \
    --beir-root "$BEIR_ROOT" \
    --expected-dim 1024 \
    --expected-features 16384 \
    --candidate-k "$CANDIDATE_K" \
    --candidate-root "$TRAIN_ROWS" \
    --candidate-root "$EVAL_ROWS" \
    --require-bm25-scores \
    --output "$PREFLIGHT_DIR/preflight.json"

backup_dir "$RUN_DIR"
mkdir -p "$RUN_DIR"
python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
    --train-root "$TRAIN_ROWS" \
    --eval-root "$EVAL_ROWS" \
    --output-dir "$RUN_DIR" \
    --init-checkpoint "$STAGE_A_CKPT" \
    --run-name "$RUN_NAME" \
    --candidate-k "$CANDIDATE_K" \
    --n-features 16384 \
    --feature-k 96 \
    --steps 5000 \
    --st-after 3500 \
    --batch-size 24 \
    --eval-every 250 \
    --device cuda \
    --clearml-project ii42_sae/M190 \
    --clearml-task-name "$RUN_NAME" \
    --fusion-normalize-sae

python3 - "$RUN_DIR/bm25sae_stageb_summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
best = summary.get('best_event') or {}
print('[m190-stageb] best_event=' + json.dumps(best, sort_keys=True))
PY
CONTAINER

chmod +x "$CONTAINER_JOB"

cat >"$HOST_JOB" <<'HOST'
#!/usr/bin/env bash
set -euo pipefail

if [ ! -f "$CLEARML_ENV" ]; then
    echo "missing ClearML env file: $CLEARML_ENV" >&2
    exit 1
fi
source "$CLEARML_ENV"

CLEARML_CONFIG_HOST_PATH="$CONTAINER_HOME/clearml.conf"
if [ -f "${CLEARML_CONFIG_FILE:-}" ]; then
    cp "$CLEARML_CONFIG_FILE" "$CLEARML_CONFIG_HOST_PATH"
else
    cat >"$CLEARML_CONFIG_HOST_PATH" <<EOF
api {
    web_server: "$CLEARML_WEB_HOST"
    api_server: "$CLEARML_API_HOST"
    files_server: "$CLEARML_FILES_HOST"
    credentials {
        "access_key" = "$CLEARML_API_ACCESS_KEY"
        "secret_key" = "$CLEARML_API_SECRET_KEY"
    }
}
sdk {
    development {
        default_output_uri: true
    }
}
EOF
fi

docker rm -f "$SESSION_NAME" >/dev/null 2>&1 || true
docker run --rm \
    --name "$SESSION_NAME" \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" \
    -e HOME=/container-home \
    -e RUN_NAME="$RUN_NAME" \
    -e RUNS_ROOT="$RUNS_ROOT" \
    -e MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \
    -e BEIR_ROOT="$BEIR_ROOT" \
    -e STAGE_A_CKPT="$STAGE_A_CKPT" \
    -e STAGE_A_SUMMARY="$STAGE_A_SUMMARY" \
    -e TRAIN_SPECS="$TRAIN_SPECS" \
    -e EVAL_SPECS="$EVAL_SPECS" \
    -e CANDIDATE_K="$CANDIDATE_K" \
    -e SOURCE_TOP_K="$SOURCE_TOP_K" \
    -e DENSE_TOP_K="$DENSE_TOP_K" \
    -e BM25_TOP_K="$BM25_TOP_K" \
    -e DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
    -e QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
    -e BM25_MAX_DF_RATIO="$BM25_MAX_DF_RATIO" \
    -e EXPECTED_TRAIN_ROWS="$EXPECTED_TRAIN_ROWS" \
    -e EXPECTED_EVAL_ROWS="$EXPECTED_EVAL_ROWS" \
    -v "$CONTAINER_HOME:/container-home" \
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \
    -v "$REMOTE_REPO:/workspace" \
    -v "$DIFFSAE_ROOT:/diffsae-codex" \
    -v "$RUNS_ROOT:$RUNS_ROOT" \
    -v "$BEIR_ROOT:$BEIR_ROOT" \
    -v "$MATERIALIZED_ROOT:$MATERIALIZED_ROOT" \
    -v "$JOB_ROOT:/job" \
    -w /workspace \
    "$IMAGE" \
    bash /job/container_stageb.sh
HOST

chmod +x "$HOST_JOB"

tmux kill-session -t "$SESSION_NAME" >/dev/null 2>&1 || true
tmux new-session -d -s "$SESSION_NAME" \
    "REMOTE_REPO='$REMOTE_REPO' RUN_NAME='$RUN_NAME' SESSION_NAME='$SESSION_NAME' RUNS_ROOT='$RUNS_ROOT' MATERIALIZED_ROOT='$MATERIALIZED_ROOT' BEIR_ROOT='$BEIR_ROOT' STAGE_A_CKPT='$STAGE_A_CKPT' STAGE_A_SUMMARY='$STAGE_A_SUMMARY' TRAIN_SPECS='$TRAIN_SPECS' EVAL_SPECS='$EVAL_SPECS' CANDIDATE_K='$CANDIDATE_K' SOURCE_TOP_K='$SOURCE_TOP_K' DENSE_TOP_K='$DENSE_TOP_K' BM25_TOP_K='$BM25_TOP_K' DOC_BATCH_SIZE='$DOC_BATCH_SIZE' QUERY_BATCH_SIZE='$QUERY_BATCH_SIZE' BM25_MAX_DF_RATIO='$BM25_MAX_DF_RATIO' EXPECTED_TRAIN_ROWS='$EXPECTED_TRAIN_ROWS' EXPECTED_EVAL_ROWS='$EXPECTED_EVAL_ROWS' DIFFSAE_ROOT='$DIFFSAE_ROOT' CLEARML_ENV='$CLEARML_ENV' CONTAINER_HOME='$CONTAINER_HOME' JOB_ROOT='$JOB_ROOT' IMAGE='$IMAGE' '$HOST_JOB' 2>&1 | tee '$LOG_PATH'"

echo "started $SESSION_NAME on $HOSTNAME"
echo "log: $LOG_PATH"
echo "job: $HOST_JOB"
REMOTE
