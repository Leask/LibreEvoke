#!/usr/bin/env bash

set -euo pipefail

# M170A broad Stage-A reset.
#
# This is the corrected M170 entrypoint: use the strict M160/PPLX broad
# manifest (BEIR + Wikipedia/arXiv/PubMed, 1024 dimensions, 16384 SAE
# features), but train with the M150-style Stage-A coverage auxiliary. BEIR
# corpus documents are unsupervised representation data; BEIR test query text
# is filtered out of the query-style rows.

SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"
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

RUN_NAME="${RUN_NAME:-ii42-m170a-broad-m150loss-v1}"
SESSION="${SESSION:-ii42_m170a_broad_m150loss_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
M150_BEIR_ROOT="${M150_BEIR_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
EXTERNAL_PPLX_ROOT="${EXTERNAL_PPLX_ROOT:-$RUNS_ROOT/m130-pplx-all-data-corpus}"
EXTERNAL_SPLIT_ROOT="${EXTERNAL_SPLIT_ROOT:-$RUNS_ROOT/m170a-pplx-source-splits}"
MANIFEST_ROOT="${MANIFEST_ROOT:-$RUNS_ROOT/m170a-broad-m150loss-manifest}"
DOCUMENTS_LIST="${DOCUMENTS_LIST:-$MANIFEST_ROOT/documents.files}"
QUERIES_LIST="${QUERIES_LIST:-$MANIFEST_ROOT/queries.files}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
CANDIDATE_EVAL_ROOT="${CANDIDATE_EVAL_ROOT:-$RUNS_ROOT/bm25sae-pplx-all-data-eval-candidate-rows}"
COVERAGE_TRAIN_ROOT="${COVERAGE_TRAIN_ROOT:-$RUNS_ROOT/m130-pplx-all-data-candidate-rows}"

BATCH_SIZE="${BATCH_SIZE:-384}"
EPOCHS="${EPOCHS:-3}"
QUERY_REPEAT="${QUERY_REPEAT:-2}"
FEATURE_K="${FEATURE_K:-96}"
N_FEATURES="${N_FEATURES:-16384}"
TOPK_ITERS="${TOPK_ITERS:-24}"
LR="${LR:-2.0e-4}"
TAU_START="${TAU_START:-1.0}"
TAU_END="${TAU_END:-0.35}"
STRAIGHT_THROUGH_AFTER_FRAC="${STRAIGHT_THROUGH_AFTER_FRAC:-0.8}"
MAX_STEPS="${MAX_STEPS:-0}"

BEIR_REPEAT="${BEIR_REPEAT:-1}"
WIKIPEDIA_REPEAT="${WIKIPEDIA_REPEAT:-16}"
ARXIV_REPEAT="${ARXIV_REPEAT:-16}"
PUBMED_REPEAT="${PUBMED_REPEAT:-16}"
EXTERNAL_BEIR_REPEAT="${EXTERNAL_BEIR_REPEAT:-4}"

COVERAGE_EVERY="${COVERAGE_EVERY:-4}"
COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-24}"
COVERAGE_RECALL_WEIGHT="${COVERAGE_RECALL_WEIGHT:-0.05}"
COVERAGE_COMPLEMENT_WEIGHT="${COVERAGE_COMPLEMENT_WEIGHT:-0.10}"
COVERAGE_DENSE_KL_WEIGHT="${COVERAGE_DENSE_KL_WEIGHT:-0.02}"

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
    CANDIDATE_EVAL_ROOT="$CANDIDATE_EVAL_ROOT" \
    COVERAGE_TRAIN_ROOT="$COVERAGE_TRAIN_ROOT" \
    BATCH_SIZE="$BATCH_SIZE" \
    EPOCHS="$EPOCHS" \
    QUERY_REPEAT="$QUERY_REPEAT" \
    FEATURE_K="$FEATURE_K" \
    N_FEATURES="$N_FEATURES" \
    TOPK_ITERS="$TOPK_ITERS" \
    LR="$LR" \
    TAU_START="$TAU_START" \
    TAU_END="$TAU_END" \
    STRAIGHT_THROUGH_AFTER_FRAC="$STRAIGHT_THROUGH_AFTER_FRAC" \
    MAX_STEPS="$MAX_STEPS" \
    BEIR_REPEAT="$BEIR_REPEAT" \
    WIKIPEDIA_REPEAT="$WIKIPEDIA_REPEAT" \
    ARXIV_REPEAT="$ARXIV_REPEAT" \
    PUBMED_REPEAT="$PUBMED_REPEAT" \
    EXTERNAL_BEIR_REPEAT="$EXTERNAL_BEIR_REPEAT" \
    COVERAGE_EVERY="$COVERAGE_EVERY" \
    COVERAGE_BATCH_SIZE="$COVERAGE_BATCH_SIZE" \
    COVERAGE_RECALL_WEIGHT="$COVERAGE_RECALL_WEIGHT" \
    COVERAGE_COMPLEMENT_WEIGHT="$COVERAGE_COMPLEMENT_WEIGHT" \
    COVERAGE_DENSE_KL_WEIGHT="$COVERAGE_DENSE_KL_WEIGHT" \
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
    --wikipedia-repeat "$WIKIPEDIA_REPEAT" \
    --arxiv-repeat "$ARXIV_REPEAT" \
    --pubmed-repeat "$PUBMED_REPEAT" \
    --external-beir-repeat "$EXTERNAL_BEIR_REPEAT" \
    --query-repeat "$QUERY_REPEAT" \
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

coverage_args=()
if [ -f "$COVERAGE_TRAIN_ROOT/candidate_rows.jsonl" ]; then
    coverage_args+=(
        --coverage-train-root "$COVERAGE_TRAIN_ROOT"
        --coverage-candidate-k 80
        --coverage-batch-size "$COVERAGE_BATCH_SIZE"
        --coverage-every "$COVERAGE_EVERY"
        --weight-coverage-recall "$COVERAGE_RECALL_WEIGHT"
        --weight-coverage-complement-ce "$COVERAGE_COMPLEMENT_WEIGHT"
        --weight-coverage-dense-kl "$COVERAGE_DENSE_KL_WEIGHT"
    )
else
    echo "coverage auxiliary disabled; missing $COVERAGE_TRAIN_ROOT" >&2
fi

candidate_eval_args=()
if [ -f "$CANDIDATE_EVAL_ROOT/candidate_rows.jsonl" ]; then
    candidate_eval_args+=(
        --candidate-eval-root "$CANDIDATE_EVAL_ROOT"
        --candidate-eval-k 80
    )
else
    echo "candidate eval disabled; missing $CANDIDATE_EVAL_ROOT" >&2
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
    --lr "$LR" \
    --epochs "$EPOCHS" \
    --expected-records "$EXPECTED_RECORDS" \
    --query-repeat "$QUERY_REPEAT" \
    --tau-start "$TAU_START" \
    --tau-end "$TAU_END" \
    --straight-through-after-frac "$STRAIGHT_THROUGH_AFTER_FRAC" \
    --eval-every 250 \
    --save-every 500 \
    --topk-iters "$TOPK_ITERS" \
    --device cuda \
    --clearml-project ii42/M170 \
    --clearml-task-name "$RUN_NAME" \
    "${max_steps_args[@]}" \
    "${coverage_args[@]}" \
    "${candidate_eval_args[@]}"
JOB
chmod +x "$JOB_SCRIPT"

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
    -e HOME=/container-home \\
    -e RUN_NAME="$RUN_NAME" \\
    -e BEIR_ROOT="$BEIR_ROOT" \\
    -e M150_BEIR_ROOT="$M150_BEIR_ROOT" \\
    -e EXTERNAL_PPLX_ROOT="$EXTERNAL_PPLX_ROOT" \\
    -e EXTERNAL_SPLIT_ROOT="$EXTERNAL_SPLIT_ROOT" \\
    -e MANIFEST_ROOT="$MANIFEST_ROOT" \\
    -e DOCUMENTS_LIST="$DOCUMENTS_LIST" \\
    -e QUERIES_LIST="$QUERIES_LIST" \\
    -e OUTPUT_DIR="$OUTPUT_DIR" \\
    -e CANDIDATE_EVAL_ROOT="$CANDIDATE_EVAL_ROOT" \\
    -e COVERAGE_TRAIN_ROOT="$COVERAGE_TRAIN_ROOT" \\
    -e BATCH_SIZE="$BATCH_SIZE" \\
    -e EPOCHS="$EPOCHS" \\
    -e QUERY_REPEAT="$QUERY_REPEAT" \\
    -e FEATURE_K="$FEATURE_K" \\
    -e N_FEATURES="$N_FEATURES" \\
    -e TOPK_ITERS="$TOPK_ITERS" \\
    -e LR="$LR" \\
    -e TAU_START="$TAU_START" \\
    -e TAU_END="$TAU_END" \\
    -e STRAIGHT_THROUGH_AFTER_FRAC="$STRAIGHT_THROUGH_AFTER_FRAC" \\
    -e MAX_STEPS="$MAX_STEPS" \\
    -e BEIR_REPEAT="$BEIR_REPEAT" \\
    -e WIKIPEDIA_REPEAT="$WIKIPEDIA_REPEAT" \\
    -e ARXIV_REPEAT="$ARXIV_REPEAT" \\
    -e PUBMED_REPEAT="$PUBMED_REPEAT" \\
    -e EXTERNAL_BEIR_REPEAT="$EXTERNAL_BEIR_REPEAT" \\
    -e COVERAGE_EVERY="$COVERAGE_EVERY" \\
    -e COVERAGE_BATCH_SIZE="$COVERAGE_BATCH_SIZE" \\
    -e COVERAGE_RECALL_WEIGHT="$COVERAGE_RECALL_WEIGHT" \\
    -e COVERAGE_COMPLEMENT_WEIGHT="$COVERAGE_COMPLEMENT_WEIGHT" \\
    -e COVERAGE_DENSE_KL_WEIGHT="$COVERAGE_DENSE_KL_WEIGHT" \\
    -v "$CONTAINER_HOME:/container-home" \\
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \\
    -v "$REPO_DIR:/workspace" \\
    -v "$DIFFSAE_DIR:/diffsae-codex" \\
    -v "$REMOTE_ROOT:$REMOTE_ROOT" \\
    -w /workspace \\
    "$IMAGE" \\
    bash "$JOB_SCRIPT"
HOST
chmod +x "$HOST_SCRIPT"

tmux new-session -d -s "$SESSION" \
    "bash '$HOST_SCRIPT' 2>&1 | tee '$LOG'"
echo "started $SESSION; log=$LOG; run=$OUTPUT_DIR"
REMOTE
