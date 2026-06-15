#!/usr/bin/env bash

set -euo pipefail

# M200 controlled Stage-A ablation runner.
#
# This runner intentionally keeps the M190 PPLX1024 replay root fixed while
# varying one Stage-A factor at a time. It separates the hard smoke stop from
# the full-run tau schedule so short runs remain comparable.

SPARK_HOST="${SPARK_HOST:-spark-2}"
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

RUN_NAME="${RUN_NAME:-ii42-m200-qrep8-stagea-smoke-v1}"
SESSION="${SESSION:-${RUN_NAME//-/_}}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
CORPUS_ROOT="${CORPUS_ROOT:-$RUNS_ROOT/ii42-m190-replay-actual-beir15-pplx1024}"
MANIFEST_ROOT="${MANIFEST_ROOT:-$RUNS_ROOT/$RUN_NAME-manifest}"
DOCUMENTS_LIST="${DOCUMENTS_LIST:-$MANIFEST_ROOT/documents.files}"
QUERIES_LIST="${QUERIES_LIST:-$MANIFEST_ROOT/queries.files}"
AUDIT_JSON="${AUDIT_JSON:-$MANIFEST_ROOT/audit.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
SKIP_AUDIT="${SKIP_AUDIT:-0}"

CANDIDATE_EVAL_ROOT="${CANDIDATE_EVAL_ROOT:-$RUNS_ROOT/ii42-m190-m150-fusionnorm-strictscale-v1-eval-candidate-rows}"
COVERAGE_TRAIN_ROOT="${COVERAGE_TRAIN_ROOT:-$RUNS_ROOT/ii42-m190-m150-fusionnorm-strictscale-v1-candidate-rows}"
USE_CANDIDATE_EVAL="${USE_CANDIDATE_EVAL:-1}"
USE_COVERAGE="${USE_COVERAGE:-0}"

BATCH_SIZE="${BATCH_SIZE:-384}"
EPOCHS="${EPOCHS:-3}"
QUERY_REPEAT="${QUERY_REPEAT:-8}"
FEATURE_K="${FEATURE_K:-96}"
N_FEATURES="${N_FEATURES:-16384}"
TOPK_ITERS="${TOPK_ITERS:-24}"
LR="${LR:-2.0e-4}"
STREAM_MODE="${STREAM_MODE:-legacy_doc_query}"
MAX_STEPS="${MAX_STEPS:-12000}"
SCHEDULE_TOTAL_STEPS="${SCHEDULE_TOTAL_STEPS:-0}"
MAX_RECORDS_PER_EPOCH="${MAX_RECORDS_PER_EPOCH:-0}"

COVERAGE_EVERY="${COVERAGE_EVERY:-4}"
COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-24}"
COVERAGE_START_FRAC="${COVERAGE_START_FRAC:-0.0}"
COVERAGE_RECALL_WEIGHT="${COVERAGE_RECALL_WEIGHT:-0.05}"
COVERAGE_COMPLEMENT_WEIGHT="${COVERAGE_COMPLEMENT_WEIGHT:-0.10}"
COVERAGE_DENSE_KL_WEIGHT="${COVERAGE_DENSE_KL_WEIGHT:-0.02}"
COVERAGE_PAIRWISE_RANK_WEIGHT="${COVERAGE_PAIRWISE_RANK_WEIGHT:-0.0}"
COVERAGE_RANK_MARGIN="${COVERAGE_RANK_MARGIN:-0.15}"

if [ "$STREAM_MODE" != "legacy_doc_query" ]; then
    echo "M200 controlled ablations require STREAM_MODE=legacy_doc_query" >&2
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
    SKIP_AUDIT="$SKIP_AUDIT" \
    CANDIDATE_EVAL_ROOT="$CANDIDATE_EVAL_ROOT" \
    COVERAGE_TRAIN_ROOT="$COVERAGE_TRAIN_ROOT" \
    USE_CANDIDATE_EVAL="$USE_CANDIDATE_EVAL" \
    USE_COVERAGE="$USE_COVERAGE" \
    BATCH_SIZE="$BATCH_SIZE" \
    EPOCHS="$EPOCHS" \
    QUERY_REPEAT="$QUERY_REPEAT" \
    FEATURE_K="$FEATURE_K" \
    N_FEATURES="$N_FEATURES" \
    TOPK_ITERS="$TOPK_ITERS" \
    LR="$LR" \
    STREAM_MODE="$STREAM_MODE" \
    MAX_STEPS="$MAX_STEPS" \
    SCHEDULE_TOTAL_STEPS="$SCHEDULE_TOTAL_STEPS" \
    MAX_RECORDS_PER_EPOCH="$MAX_RECORDS_PER_EPOCH" \
    COVERAGE_EVERY="$COVERAGE_EVERY" \
    COVERAGE_BATCH_SIZE="$COVERAGE_BATCH_SIZE" \
    COVERAGE_START_FRAC="$COVERAGE_START_FRAC" \
    COVERAGE_RECALL_WEIGHT="$COVERAGE_RECALL_WEIGHT" \
    COVERAGE_COMPLEMENT_WEIGHT="$COVERAGE_COMPLEMENT_WEIGHT" \
    COVERAGE_DENSE_KL_WEIGHT="$COVERAGE_DENSE_KL_WEIGHT" \
    COVERAGE_PAIRWISE_RANK_WEIGHT="$COVERAGE_PAIRWISE_RANK_WEIGHT" \
    COVERAGE_RANK_MARGIN="$COVERAGE_RANK_MARGIN" \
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

if [ "$SKIP_AUDIT" = "1" ]; then
    for file in "$DOCUMENTS_LIST" "$QUERIES_LIST" "$AUDIT_JSON"; do
        if [ ! -f "$file" ]; then
            echo "missing audit reuse file: $file" >&2
            exit 1
        fi
    done
else
    python3 "$REPO_DIR/scripts/research_sae_m190_replay_actual_audit.py" \
        --root "$CORPUS_ROOT" \
        --beir-root "$BEIR_ROOT" \
        --manifest-root "$MANIFEST_ROOT" \
        --output-json "$AUDIT_JSON" \
        --query-repeat "$QUERY_REPEAT" \
        --write-list-files
fi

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

if [ "$SCHEDULE_TOTAL_STEPS" = "0" ]; then
    SCHEDULE_TOTAL_STEPS="$(
        python3 - "$EXPECTED_RECORDS" "$EPOCHS" "$BATCH_SIZE" <<'PY'
import math
import sys

expected = int(sys.argv[1])
epochs = int(sys.argv[2])
batch = int(sys.argv[3])
print(math.ceil(expected * max(1, epochs) / max(1, batch)))
PY
    )"
fi

if [ "$USE_COVERAGE" = "1" ] && [ ! -f "$COVERAGE_TRAIN_ROOT/candidate_rows.jsonl" ]; then
    echo "missing required coverage rows: $COVERAGE_TRAIN_ROOT" >&2
    exit 1
fi
if [ "$USE_CANDIDATE_EVAL" = "1" ] && [ ! -f "$CANDIDATE_EVAL_ROOT/candidate_rows.jsonl" ]; then
    echo "missing required candidate eval rows: $CANDIDATE_EVAL_ROOT" >&2
    exit 1
fi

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

coverage_args=()
if [ "$USE_COVERAGE" = "1" ]; then
    coverage_args+=(
        --coverage-train-root "$COVERAGE_TRAIN_ROOT"
        --coverage-candidate-k 80
        --coverage-batch-size "$COVERAGE_BATCH_SIZE"
        --coverage-every "$COVERAGE_EVERY"
        --coverage-start-frac "$COVERAGE_START_FRAC"
        --weight-coverage-recall "$COVERAGE_RECALL_WEIGHT"
        --weight-coverage-complement-ce "$COVERAGE_COMPLEMENT_WEIGHT"
        --weight-coverage-dense-kl "$COVERAGE_DENSE_KL_WEIGHT"
        --weight-coverage-pairwise-rank "$COVERAGE_PAIRWISE_RANK_WEIGHT"
        --coverage-rank-margin "$COVERAGE_RANK_MARGIN"
    )
fi

candidate_eval_args=()
if [ "$USE_CANDIDATE_EVAL" = "1" ]; then
    candidate_eval_args+=(
        --candidate-eval-root "$CANDIDATE_EVAL_ROOT"
        --candidate-eval-k 80
    )
fi

max_steps_args=()
if [ "$MAX_STEPS" != "0" ]; then
    max_steps_args+=(--max-steps "$MAX_STEPS")
fi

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
    --max-records-per-epoch "$MAX_RECORDS_PER_EPOCH" \
    --schedule-total-steps "$SCHEDULE_TOTAL_STEPS" \
    --eval-every 250 \
    --save-every 500 \
    --topk-iters "$TOPK_ITERS" \
    --device cuda \
    --clearml-project ii42/M200 \
    --clearml-task-name "$RUN_NAME" \
    "${max_steps_args[@]}" \
    "${coverage_args[@]}" \
    "${candidate_eval_args[@]}"
JOB

cat > "$HOST_SCRIPT" <<HOST
#!/usr/bin/env bash
set -euo pipefail

docker run --rm \\
    --name "$CONTAINER" \\
    --gpus all \\
    --ipc=host \\
    --shm-size 8g \\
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
    -e SCHEDULE_TOTAL_STEPS="$SCHEDULE_TOTAL_STEPS" \\
    -e MAX_RECORDS_PER_EPOCH="$MAX_RECORDS_PER_EPOCH" \\
    -e TOPK_ITERS="$TOPK_ITERS" \\
    -e USE_COVERAGE="$USE_COVERAGE" \\
    -e COVERAGE_TRAIN_ROOT="$COVERAGE_TRAIN_ROOT" \\
    -e COVERAGE_EVERY="$COVERAGE_EVERY" \\
    -e COVERAGE_BATCH_SIZE="$COVERAGE_BATCH_SIZE" \\
    -e COVERAGE_START_FRAC="$COVERAGE_START_FRAC" \\
    -e COVERAGE_RECALL_WEIGHT="$COVERAGE_RECALL_WEIGHT" \\
    -e COVERAGE_COMPLEMENT_WEIGHT="$COVERAGE_COMPLEMENT_WEIGHT" \\
    -e COVERAGE_DENSE_KL_WEIGHT="$COVERAGE_DENSE_KL_WEIGHT" \\
    -e COVERAGE_PAIRWISE_RANK_WEIGHT="$COVERAGE_PAIRWISE_RANK_WEIGHT" \\
    -e COVERAGE_RANK_MARGIN="$COVERAGE_RANK_MARGIN" \\
    -e USE_CANDIDATE_EVAL="$USE_CANDIDATE_EVAL" \\
    -e CANDIDATE_EVAL_ROOT="$CANDIDATE_EVAL_ROOT" \\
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
echo "run: $OUTPUT_DIR"
echo "expected_records: $EXPECTED_RECORDS"
echo "schedule_total_steps: $SCHEDULE_TOTAL_STEPS"
REMOTE
