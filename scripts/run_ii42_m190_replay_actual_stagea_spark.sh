#!/usr/bin/env bash

set -euo pipefail

# M190 replay-actual Stage A.
#
# This is a strict M150A1 Stage-A replay over the audited BEIR15-only PPLX
# 1024-dimensional root. It intentionally does not use M180 row-weighted
# manifests, new coverage rows, or candidate-eval checkpoint selection.

SPARK_HOST="${SPARK_HOST:-spark-1}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
DATA_ROOT="${DATA_ROOT:-$REMOTE_ROOT/data}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CLEARML_ENV="${CLEARML_ENV:-$REMOTE_ROOT/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
SSH_CONNECT_TIMEOUT="${SSH_CONNECT_TIMEOUT:-10}"
SSH_OPTS=(-o "ConnectTimeout=$SSH_CONNECT_TIMEOUT" -o BatchMode=yes)

RUN_NAME="${RUN_NAME:-ii42-m190-m150a1-replay-stagea-v1}"
SESSION="${SESSION:-ii42_m190_m150a1_replay_stagea_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
CORPUS_ROOT="${CORPUS_ROOT:-$RUNS_ROOT/ii42-m190-replay-actual-beir15-pplx1024}"
MANIFEST_ROOT="${MANIFEST_ROOT:-$RUNS_ROOT/ii42-m190-replay-actual-manifest}"
DOCUMENTS_LIST="${DOCUMENTS_LIST:-$MANIFEST_ROOT/documents.files}"
QUERIES_LIST="${QUERIES_LIST:-$MANIFEST_ROOT/queries.files}"
AUDIT_JSON="${AUDIT_JSON:-$MANIFEST_ROOT/replay_actual_audit.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"

BATCH_SIZE="${BATCH_SIZE:-384}"
EPOCHS="${EPOCHS:-3}"
QUERY_REPEAT="${QUERY_REPEAT:-2}"
FEATURE_K="${FEATURE_K:-96}"
N_FEATURES="${N_FEATURES:-16384}"
TOPK_ITERS="${TOPK_ITERS:-24}"
LR="${LR:-2.0e-4}"
STREAM_MODE="${STREAM_MODE:-legacy_doc_query}"
MAX_STEPS="${MAX_STEPS:-0}"
MAX_RECORDS_PER_EPOCH="${MAX_RECORDS_PER_EPOCH:-0}"

if [ "$STREAM_MODE" != "legacy_doc_query" ]; then
    echo "M190 replay-actual requires STREAM_MODE=legacy_doc_query" >&2
    exit 1
fi

sync_required_scripts() {
    if [ "${SYNC_SCRIPTS:-1}" != "1" ]; then
        return
    fi
    rsync -az \
        scripts/research_sae_m190_replay_actual_audit.py \
        scripts/research_sae_m130_bm25sae_stage_a_pretrain.py \
        "$SPARK_HOST:$REPO_DIR/scripts/"
}

sync_required_scripts

ssh "${SSH_OPTS[@]}" "$SPARK_HOST" \
    REMOTE_ROOT="$REMOTE_ROOT" \
    REPO_DIR="$REPO_DIR" \
    DIFFSAE_DIR="$DIFFSAE_DIR" \
    RUNS_ROOT="$RUNS_ROOT" \
    DATA_ROOT="$DATA_ROOT" \
    LOG_ROOT="$LOG_ROOT" \
    CLEARML_ENV="$CLEARML_ENV" \
    CONTAINER_HOME="$CONTAINER_HOME" \
    IMAGE="$IMAGE" \
    RUN_NAME="$RUN_NAME" \
    SESSION="$SESSION" \
    CONTAINER="$CONTAINER" \
    LOG="$LOG" \
    BEIR_ROOT="$BEIR_ROOT" \
    CORPUS_ROOT="$CORPUS_ROOT" \
    MANIFEST_ROOT="$MANIFEST_ROOT" \
    DOCUMENTS_LIST="$DOCUMENTS_LIST" \
    QUERIES_LIST="$QUERIES_LIST" \
    AUDIT_JSON="$AUDIT_JSON" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    BATCH_SIZE="$BATCH_SIZE" \
    EPOCHS="$EPOCHS" \
    QUERY_REPEAT="$QUERY_REPEAT" \
    FEATURE_K="$FEATURE_K" \
    N_FEATURES="$N_FEATURES" \
    TOPK_ITERS="$TOPK_ITERS" \
    LR="$LR" \
    STREAM_MODE="$STREAM_MODE" \
    MAX_STEPS="$MAX_STEPS" \
    MAX_RECORDS_PER_EPOCH="$MAX_RECORDS_PER_EPOCH" \
    bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME" "$MANIFEST_ROOT"
for file in "$CLEARML_ENV"; do
    if [ ! -f "$file" ]; then
        echo "missing required file: $file" >&2
        exit 1
    fi
done
for dir in "$REPO_DIR" "$DIFFSAE_DIR" "$CORPUS_ROOT" "$BEIR_ROOT"; do
    if [ ! -d "$dir" ]; then
        echo "missing required directory: $dir" >&2
        exit 1
    fi
done

python3 "$REPO_DIR/scripts/research_sae_m190_replay_actual_audit.py" \
    --root "$CORPUS_ROOT" \
    --beir-root "$BEIR_ROOT" \
    --manifest-root "$MANIFEST_ROOT" \
    --output-json "$AUDIT_JSON" \
    --query-repeat "$QUERY_REPEAT" \
    --write-list-files

EXPECTED_RECORDS="$(
    python3 - "$AUDIT_JSON" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
if summary['failures']:
    raise SystemExit('audit has failures')
print(int(summary['expected_records_per_epoch']))
PY
)"

tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
if [ -d "$OUTPUT_DIR" ]; then
    mv "$OUTPUT_DIR" "$OUTPUT_DIR.backup.$(date +%Y%m%d-%H%M%S)"
fi

JOB_DIR="$RUNS_ROOT/$RUN_NAME-job"
JOB_SCRIPT="$JOB_DIR/container_job.sh"
HOST_SCRIPT="$JOB_DIR/host_job.sh"
mkdir -p "$JOB_DIR"

cat > "$JOB_SCRIPT" <<'JOB'
#!/usr/bin/env bash
set -euo pipefail

source /clearml_env.sh || true
export CLEARML_CONFIG_FILE=/container-home/clearml.conf
python3 -m pip install --quiet --user clearml
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

python3 scripts/research_sae_m130_bm25sae_stage_a_pretrain.py \
    --documents-list "$DOCUMENTS_LIST" \
    --queries-list "$QUERIES_LIST" \
    --output-dir "$OUTPUT_DIR" \
    --run-name "$RUN_NAME" \
    --n-features "$N_FEATURES" \
    --feature-k "$FEATURE_K" \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --expected-records "$EXPECTED_RECORDS" \
    --query-repeat "$QUERY_REPEAT" \
    --stream-mode "$STREAM_MODE" \
    --lr "$LR" \
    --max-steps "$MAX_STEPS" \
    --max-records-per-epoch "$MAX_RECORDS_PER_EPOCH" \
    --eval-every 250 \
    --save-every 500 \
    --topk-iters "$TOPK_ITERS" \
    --device cuda \
    --clearml-project ii42_sae/M190 \
    --clearml-task-name "$RUN_NAME"
JOB

cat > "$HOST_SCRIPT" <<HOST
#!/usr/bin/env bash
set -euo pipefail

source "$CLEARML_ENV" || true
docker run --rm \\
    --name "$CONTAINER" \\
    --gpus all \\
    --ipc=host \\
    --ulimit memlock=-1 \\
    --ulimit stack=67108864 \\
    --user "\$(id -u):\$(id -g)" \\
    -e HOME=/container-home \\
    -e RUN_NAME="$RUN_NAME" \\
    -e DOCUMENTS_LIST="$DOCUMENTS_LIST" \\
    -e QUERIES_LIST="$QUERIES_LIST" \\
    -e OUTPUT_DIR="$OUTPUT_DIR" \\
    -e N_FEATURES="$N_FEATURES" \\
    -e FEATURE_K="$FEATURE_K" \\
    -e BATCH_SIZE="$BATCH_SIZE" \\
    -e EPOCHS="$EPOCHS" \\
    -e EXPECTED_RECORDS="$EXPECTED_RECORDS" \\
    -e QUERY_REPEAT="$QUERY_REPEAT" \\
    -e STREAM_MODE="$STREAM_MODE" \\
    -e LR="$LR" \\
    -e MAX_STEPS="$MAX_STEPS" \\
    -e MAX_RECORDS_PER_EPOCH="$MAX_RECORDS_PER_EPOCH" \\
    -e TOPK_ITERS="$TOPK_ITERS" \\
    -v "$CONTAINER_HOME:/container-home" \\
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \\
    -v "$REPO_DIR:/workspace" \\
    -v "$DIFFSAE_DIR:/diffsae-codex" \\
    -v "$RUNS_ROOT:$RUNS_ROOT" \\
    -w /workspace \\
    "$IMAGE" \\
    bash "$JOB_SCRIPT"
HOST

chmod +x "$JOB_SCRIPT" "$HOST_SCRIPT"
tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"
echo "started $SESSION"
echo "log: $LOG"
echo "audit: $AUDIT_JSON"
echo "output: $OUTPUT_DIR"
REMOTE
