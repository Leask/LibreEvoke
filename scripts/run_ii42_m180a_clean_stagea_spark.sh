#!/usr/bin/env bash

set -euo pipefail

# M180A clean Stage-A.
#
# This run restarts Stage A from scratch with the strict broad PPLX data
# contract, but keeps the actual M150A1/M160A representation objective clean:
# no stale M130 coverage rows and no final BM25+SAE ranking loss.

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

RUN_NAME="${RUN_NAME:-ii42-m180a-clean-stagea-v1}"
SESSION="${SESSION:-ii42_m180a_clean_stagea_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
M150_BEIR_ROOT="${M150_BEIR_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
EXTERNAL_PPLX_ROOT="${EXTERNAL_PPLX_ROOT:-$RUNS_ROOT/m130-pplx-all-data-corpus}"
EXTERNAL_SPLIT_ROOT="${EXTERNAL_SPLIT_ROOT:-$RUNS_ROOT/m180a-pplx-source-splits}"
MANIFEST_ROOT="${MANIFEST_ROOT:-$RUNS_ROOT/m180a-clean-stagea-manifest}"
DOCUMENTS_LIST="${DOCUMENTS_LIST:-$MANIFEST_ROOT/documents.files}"
QUERIES_LIST="${QUERIES_LIST:-$MANIFEST_ROOT/queries.files}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"

BATCH_SIZE="${BATCH_SIZE:-384}"
EPOCHS="${EPOCHS:-3}"
FEATURE_K="${FEATURE_K:-96}"
N_FEATURES="${N_FEATURES:-16384}"
TOPK_ITERS="${TOPK_ITERS:-24}"
LR="${LR:-2.0e-4}"
TAU_START="${TAU_START:-1.0}"
TAU_END="${TAU_END:-0.35}"
STRAIGHT_THROUGH_AFTER_FRAC="${STRAIGHT_THROUGH_AFTER_FRAC:-0.8}"
MAX_STEPS="${MAX_STEPS:-0}"
STREAM_MODE="${STREAM_MODE:-combined_row_weighted}"

BEIR_REPEAT="${BEIR_REPEAT:-1}"
BEIR_QUERY_REPEAT="${BEIR_QUERY_REPEAT:-2}"
WIKIPEDIA_REPEAT="${WIKIPEDIA_REPEAT:-16}"
ARXIV_REPEAT="${ARXIV_REPEAT:-16}"
PUBMED_REPEAT="${PUBMED_REPEAT:-16}"
EXTERNAL_BEIR_REPEAT="${EXTERNAL_BEIR_REPEAT:-4}"
WIKIPEDIA_QUERY_REPEAT="${WIKIPEDIA_QUERY_REPEAT:-8}"
ARXIV_QUERY_REPEAT="${ARXIV_QUERY_REPEAT:-8}"
PUBMED_QUERY_REPEAT="${PUBMED_QUERY_REPEAT:-8}"
EXTERNAL_BEIR_QUERY_REPEAT="${EXTERNAL_BEIR_QUERY_REPEAT:-4}"

# The manifest now owns query exposure. Do not multiply it again in the
# training script.
TRAIN_QUERY_REPEAT="${TRAIN_QUERY_REPEAT:-1}"

MIN_BEIR_DOC_RATIO="${MIN_BEIR_DOC_RATIO:-0.68}"
MAX_BEIR_DOC_RATIO="${MAX_BEIR_DOC_RATIO:-0.74}"
MIN_BEIR_QUERY_RATIO="${MIN_BEIR_QUERY_RATIO:-0.035}"
MAX_BEIR_QUERY_RATIO="${MAX_BEIR_QUERY_RATIO:-0.065}"
MIN_NEUTRAL_DOC_RATIO="${MIN_NEUTRAL_DOC_RATIO:-0.18}"
MAX_NEUTRAL_DOC_RATIO="${MAX_NEUTRAL_DOC_RATIO:-0.26}"
MIN_NEUTRAL_QUERY_RATIO="${MIN_NEUTRAL_QUERY_RATIO:-0.02}"
MAX_NEUTRAL_QUERY_RATIO="${MAX_NEUTRAL_QUERY_RATIO:-0.05}"

sync_required_scripts() {
    if [ "${SYNC_SCRIPTS:-1}" != "1" ]; then
        return
    fi
    rsync -az \
        scripts/research_sae_m160a_build_stage_a_manifest.py \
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
    M150_BEIR_ROOT="$M150_BEIR_ROOT" \
    EXTERNAL_PPLX_ROOT="$EXTERNAL_PPLX_ROOT" \
    EXTERNAL_SPLIT_ROOT="$EXTERNAL_SPLIT_ROOT" \
    MANIFEST_ROOT="$MANIFEST_ROOT" \
    DOCUMENTS_LIST="$DOCUMENTS_LIST" \
    QUERIES_LIST="$QUERIES_LIST" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    BATCH_SIZE="$BATCH_SIZE" \
    EPOCHS="$EPOCHS" \
    FEATURE_K="$FEATURE_K" \
    N_FEATURES="$N_FEATURES" \
    TOPK_ITERS="$TOPK_ITERS" \
    LR="$LR" \
    TAU_START="$TAU_START" \
    TAU_END="$TAU_END" \
    STRAIGHT_THROUGH_AFTER_FRAC="$STRAIGHT_THROUGH_AFTER_FRAC" \
    MAX_STEPS="$MAX_STEPS" \
    STREAM_MODE="$STREAM_MODE" \
    BEIR_REPEAT="$BEIR_REPEAT" \
    BEIR_QUERY_REPEAT="$BEIR_QUERY_REPEAT" \
    WIKIPEDIA_REPEAT="$WIKIPEDIA_REPEAT" \
    ARXIV_REPEAT="$ARXIV_REPEAT" \
    PUBMED_REPEAT="$PUBMED_REPEAT" \
    EXTERNAL_BEIR_REPEAT="$EXTERNAL_BEIR_REPEAT" \
    WIKIPEDIA_QUERY_REPEAT="$WIKIPEDIA_QUERY_REPEAT" \
    ARXIV_QUERY_REPEAT="$ARXIV_QUERY_REPEAT" \
    PUBMED_QUERY_REPEAT="$PUBMED_QUERY_REPEAT" \
    EXTERNAL_BEIR_QUERY_REPEAT="$EXTERNAL_BEIR_QUERY_REPEAT" \
    TRAIN_QUERY_REPEAT="$TRAIN_QUERY_REPEAT" \
    MIN_BEIR_DOC_RATIO="$MIN_BEIR_DOC_RATIO" \
    MAX_BEIR_DOC_RATIO="$MAX_BEIR_DOC_RATIO" \
    MIN_BEIR_QUERY_RATIO="$MIN_BEIR_QUERY_RATIO" \
    MAX_BEIR_QUERY_RATIO="$MAX_BEIR_QUERY_RATIO" \
    MIN_NEUTRAL_DOC_RATIO="$MIN_NEUTRAL_DOC_RATIO" \
    MAX_NEUTRAL_DOC_RATIO="$MAX_NEUTRAL_DOC_RATIO" \
    MIN_NEUTRAL_QUERY_RATIO="$MIN_NEUTRAL_QUERY_RATIO" \
    MAX_NEUTRAL_QUERY_RATIO="$MAX_NEUTRAL_QUERY_RATIO" \
    bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME" "$MANIFEST_ROOT"
for file in "$CLEARML_ENV"; do
    if [ ! -f "$file" ]; then
        echo "missing required file: $file" >&2
        exit 1
    fi
done
for dir in "$REPO_DIR" "$DIFFSAE_DIR" "$M150_BEIR_ROOT" "$EXTERNAL_PPLX_ROOT"; do
    if [ ! -d "$dir" ]; then
        echo "missing required directory: $dir" >&2
        exit 1
    fi
done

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

python3 scripts/research_sae_m160a_build_stage_a_manifest.py \
    --m150-beir-root "$M150_BEIR_ROOT" \
    --beir-root "$BEIR_ROOT" \
    --external-pplx-root "$EXTERNAL_PPLX_ROOT" \
    --external-split-root "$EXTERNAL_SPLIT_ROOT" \
    --output-root "$MANIFEST_ROOT" \
    --beir-repeat "$BEIR_REPEAT" \
    --beir-query-repeat "$BEIR_QUERY_REPEAT" \
    --wikipedia-repeat "$WIKIPEDIA_REPEAT" \
    --arxiv-repeat "$ARXIV_REPEAT" \
    --pubmed-repeat "$PUBMED_REPEAT" \
    --external-beir-repeat "$EXTERNAL_BEIR_REPEAT" \
    --wikipedia-query-repeat "$WIKIPEDIA_QUERY_REPEAT" \
    --arxiv-query-repeat "$ARXIV_QUERY_REPEAT" \
    --pubmed-query-repeat "$PUBMED_QUERY_REPEAT" \
    --external-beir-query-repeat "$EXTERNAL_BEIR_QUERY_REPEAT" \
    --query-repeat "$TRAIN_QUERY_REPEAT" \
    --exclude-test-query-text \
    | tee "$MANIFEST_ROOT/build.log"

EXPECTED_RECORDS="$(
    python3 - "$MANIFEST_ROOT/manifest_summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
print(int(summary['expected_records_per_epoch']))
PY
)"

python3 - "$MANIFEST_ROOT/manifest_summary.json" "$MANIFEST_ROOT/m180_ratio_audit.json" <<'PY'
import json
import os
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
audit_path = Path(sys.argv[2])
summary = json.loads(summary_path.read_text(encoding='utf-8'))
query_repeat = int(summary['query_repeat'])

def spec_rows(row, is_query):
    value = int(
        row.get('rows_after_repeat')
        or row.get('rows_after_repeat_before_query_repeat')
        or 0
    )
    return value * query_repeat if is_query else value

groups = {
    'beir_doc': 0,
    'beir_query': 0,
    'neutral_doc': 0,
    'neutral_query': 0,
}
for row in summary.get('documents_specs', []):
    label = str(row['label'])
    if label.startswith('beir:'):
        groups['beir_doc'] += spec_rows(row, False)
    elif label.startswith('neutral:'):
        groups['neutral_doc'] += spec_rows(row, False)
for row in summary.get('queries_specs', []):
    label = str(row['label'])
    if label.startswith('beir_query:'):
        groups['beir_query'] += spec_rows(row, True)
    elif label.startswith('neutral_query:'):
        groups['neutral_query'] += spec_rows(row, True)

total = sum(groups.values())
ratios = {
    key: (float(value) / float(total) if total else 0.0)
    for key, value in groups.items()
}
checks = {
    'beir_doc': (
        float(os.environ['MIN_BEIR_DOC_RATIO']),
        float(os.environ['MAX_BEIR_DOC_RATIO']),
    ),
    'beir_query': (
        float(os.environ['MIN_BEIR_QUERY_RATIO']),
        float(os.environ['MAX_BEIR_QUERY_RATIO']),
    ),
    'neutral_doc': (
        float(os.environ['MIN_NEUTRAL_DOC_RATIO']),
        float(os.environ['MAX_NEUTRAL_DOC_RATIO']),
    ),
    'neutral_query': (
        float(os.environ['MIN_NEUTRAL_QUERY_RATIO']),
        float(os.environ['MAX_NEUTRAL_QUERY_RATIO']),
    ),
}
errors = []
for key, (lower, upper) in checks.items():
    value = ratios[key]
    if value < lower or value > upper:
        errors.append(f'{key} ratio {value:.6f} outside [{lower}, {upper}]')

payload = {
    'errors': errors,
    'expected_records_per_epoch': summary['expected_records_per_epoch'],
    'groups': groups,
    'query_repeat': query_repeat,
    'ratios': ratios,
    'status': 'failed' if errors else 'passed',
}
audit_path.write_text(
    json.dumps(payload, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
print(json.dumps(payload, indent=2, sort_keys=True))
if errors:
    raise SystemExit('M180 ratio audit failed')
PY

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
    --lr "$LR" \
    --epochs "$EPOCHS" \
    --expected-records "$EXPECTED_RECORDS" \
    --query-repeat "$TRAIN_QUERY_REPEAT" \
    --tau-start "$TAU_START" \
    --tau-end "$TAU_END" \
    --straight-through-after-frac "$STRAIGHT_THROUGH_AFTER_FRAC" \
    --stream-mode "$STREAM_MODE" \
    --eval-every 250 \
    --save-every 500 \
    --topk-iters "$TOPK_ITERS" \
    --device cuda \
    --clearml-project ii42/M180 \
    --clearml-task-name "$RUN_NAME" \
    "${max_steps_args[@]}"
JOB
chmod +x "$JOB_SCRIPT"

cat > "$HOST_SCRIPT" <<HOST
#!/usr/bin/env bash
set -euo pipefail
docker run --rm \\
    --name "$CONTAINER" \\
    --gpus all \\
    --ipc=host \\
    --ulimit memlock=-1 \\
    --ulimit stack=67108864 \\
    -e HOME=/container-home \\
    -e M150_BEIR_ROOT="$M150_BEIR_ROOT" \\
    -e BEIR_ROOT="$BEIR_ROOT" \\
    -e EXTERNAL_PPLX_ROOT="$EXTERNAL_PPLX_ROOT" \\
    -e EXTERNAL_SPLIT_ROOT="$EXTERNAL_SPLIT_ROOT" \\
    -e MANIFEST_ROOT="$MANIFEST_ROOT" \\
    -e DOCUMENTS_LIST="$DOCUMENTS_LIST" \\
    -e QUERIES_LIST="$QUERIES_LIST" \\
    -e OUTPUT_DIR="$OUTPUT_DIR" \\
    -e RUN_NAME="$RUN_NAME" \\
    -e BATCH_SIZE="$BATCH_SIZE" \\
    -e EPOCHS="$EPOCHS" \\
    -e FEATURE_K="$FEATURE_K" \\
    -e N_FEATURES="$N_FEATURES" \\
    -e TOPK_ITERS="$TOPK_ITERS" \\
    -e LR="$LR" \\
    -e TAU_START="$TAU_START" \\
    -e TAU_END="$TAU_END" \\
    -e STRAIGHT_THROUGH_AFTER_FRAC="$STRAIGHT_THROUGH_AFTER_FRAC" \\
    -e MAX_STEPS="$MAX_STEPS" \\
    -e STREAM_MODE="$STREAM_MODE" \\
    -e BEIR_REPEAT="$BEIR_REPEAT" \\
    -e BEIR_QUERY_REPEAT="$BEIR_QUERY_REPEAT" \\
    -e WIKIPEDIA_REPEAT="$WIKIPEDIA_REPEAT" \\
    -e ARXIV_REPEAT="$ARXIV_REPEAT" \\
    -e PUBMED_REPEAT="$PUBMED_REPEAT" \\
    -e EXTERNAL_BEIR_REPEAT="$EXTERNAL_BEIR_REPEAT" \\
    -e WIKIPEDIA_QUERY_REPEAT="$WIKIPEDIA_QUERY_REPEAT" \\
    -e ARXIV_QUERY_REPEAT="$ARXIV_QUERY_REPEAT" \\
    -e PUBMED_QUERY_REPEAT="$PUBMED_QUERY_REPEAT" \\
    -e EXTERNAL_BEIR_QUERY_REPEAT="$EXTERNAL_BEIR_QUERY_REPEAT" \\
    -e TRAIN_QUERY_REPEAT="$TRAIN_QUERY_REPEAT" \\
    -e MIN_BEIR_DOC_RATIO="$MIN_BEIR_DOC_RATIO" \\
    -e MAX_BEIR_DOC_RATIO="$MAX_BEIR_DOC_RATIO" \\
    -e MIN_BEIR_QUERY_RATIO="$MIN_BEIR_QUERY_RATIO" \\
    -e MAX_BEIR_QUERY_RATIO="$MAX_BEIR_QUERY_RATIO" \\
    -e MIN_NEUTRAL_DOC_RATIO="$MIN_NEUTRAL_DOC_RATIO" \\
    -e MAX_NEUTRAL_DOC_RATIO="$MAX_NEUTRAL_DOC_RATIO" \\
    -e MIN_NEUTRAL_QUERY_RATIO="$MIN_NEUTRAL_QUERY_RATIO" \\
    -e MAX_NEUTRAL_QUERY_RATIO="$MAX_NEUTRAL_QUERY_RATIO" \\
    -v "$CONTAINER_HOME:/container-home" \\
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \\
    -v "$REPO_DIR:/workspace" \\
    -v "$DIFFSAE_DIR:/diffsae-codex" \\
    -v "$REMOTE_ROOT:$REMOTE_ROOT" \\
    -w /workspace \\
    "$IMAGE" \\
    "$JOB_SCRIPT"
HOST
chmod +x "$HOST_SCRIPT"

tmux new-session -d -s "$SESSION" "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"
echo "started tmux session: $SESSION"
echo "log: $LOG"
echo "manifest: $MANIFEST_ROOT"
echo "output: $OUTPUT_DIR"
REMOTE
