#!/usr/bin/env bash

set -euo pipefail

RUN_NAME="${RUN_NAME:-bm25sae-m150-pplx16384k96-stagea-v1}"
SESSION_NAME="${SESSION_NAME:-bm25sae_m150_stagea_pplx16384k96}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/leask/psql_bm25s_sae}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
LOG_ROOT="${LOG_ROOT:-/home/huoju/leask/logs}"
CLEARML_ENV="${CLEARML_ENV:-/home/huoju/leask/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-/home/huoju/leask/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

CORPUS_ROOT="${CORPUS_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
MANIFEST_ROOT="${MANIFEST_ROOT:-$RUNS_ROOT/m150-broad-stage-a-manifest}"
DOCUMENTS_LIST="${DOCUMENTS_LIST:-$MANIFEST_ROOT/documents.files}"
QUERIES_LIST="${QUERIES_LIST:-$MANIFEST_ROOT/queries.files}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
LOG_PATH="${LOG_PATH:-$LOG_ROOT/$SESSION_NAME.log}"
COVERAGE_TRAIN_ROOT="${COVERAGE_TRAIN_ROOT:-$RUNS_ROOT/m130-pplx-all-data-candidate-rows}"
CANDIDATE_EVAL_ROOT="${CANDIDATE_EVAL_ROOT:-$RUNS_ROOT/bm25sae-pplx-all-data-eval-candidate-rows}"

BATCH_SIZE="${BATCH_SIZE:-384}"
EPOCHS="${EPOCHS:-3}"
EXPECTED_RECORDS="${EXPECTED_RECORDS:-0}"
QUERY_REPEAT="${QUERY_REPEAT:-2}"
FEATURE_K="${FEATURE_K:-96}"
N_FEATURES="${N_FEATURES:-16384}"
TOPK_ITERS="${TOPK_ITERS:-24}"
COVERAGE_EVERY="${COVERAGE_EVERY:-4}"
COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-24}"
COVERAGE_RECALL_WEIGHT="${COVERAGE_RECALL_WEIGHT:-0.05}"
COVERAGE_COMPLEMENT_WEIGHT="${COVERAGE_COMPLEMENT_WEIGHT:-0.10}"
COVERAGE_DENSE_KL_WEIGHT="${COVERAGE_DENSE_KL_WEIGHT:-0.02}"

DATASETS=(
    nfcorpus
    scifact
    arguana
    scidocs
    fiqa
    trec-covid
    webis-touche2020
    cqadupstack
    quora
    nq
    dbpedia-entity
    hotpotqa
    fever
    climate-fever
    msmarco
)

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME" "$MANIFEST_ROOT"

if [ ! -f "$CLEARML_ENV" ]; then
    echo "missing ClearML env file: $CLEARML_ENV" >&2
    exit 1
fi
source "$CLEARML_ENV"
CLEARML_API_HOST="${CLEARML_API_HOST:?missing CLEARML_API_HOST}"
CLEARML_WEB_HOST="${CLEARML_WEB_HOST:?missing CLEARML_WEB_HOST}"
CLEARML_FILES_HOST="${CLEARML_FILES_HOST:?missing CLEARML_FILES_HOST}"
CLEARML_CONFIG_HOST_PATH="$CONTAINER_HOME/clearml.conf"
if [ -f "${CLEARML_CONFIG_FILE:-}" ]; then
    cp "$CLEARML_CONFIG_FILE" "$CLEARML_CONFIG_HOST_PATH"
else
    CLEARML_API_ACCESS_KEY="${CLEARML_API_ACCESS_KEY:?missing CLEARML_API_ACCESS_KEY}"
    CLEARML_API_SECRET_KEY="${CLEARML_API_SECRET_KEY:?missing CLEARML_API_SECRET_KEY}"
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
if [ -z "${CLEARML_API_ACCESS_KEY:-}" ] || [ -z "${CLEARML_API_SECRET_KEY:-}" ]; then
    read -r CLEARML_API_ACCESS_KEY CLEARML_API_SECRET_KEY < <(
        python3 - "$CLEARML_CONFIG_HOST_PATH" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding='utf-8')
access = re.search(r'"access_key"\s*=\s*"([^"]+)"', text)
secret = re.search(r'"secret_key"\s*=\s*"([^"]+)"', text)
if not access or not secret:
    raise SystemExit('ClearML config does not contain SDK credentials')
print(access.group(1), secret.group(1))
PY
    )
fi

>"$DOCUMENTS_LIST"
>"$QUERIES_LIST"
for dataset in "${DATASETS[@]}"; do
    dataset_root="$CORPUS_ROOT/$dataset"
    if [ ! -f "$dataset_root/.materialized_done" ]; then
        echo "missing M150 materialization marker: $dataset_root" >&2
        exit 1
    fi
    if [ ! -f "$dataset_root/documents.jsonl" ]; then
        echo "missing M150 documents embeddings: $dataset_root/documents.jsonl" >&2
        exit 1
    fi
    if [ ! -f "$dataset_root/queries.jsonl" ]; then
        echo "missing M150 query embeddings: $dataset_root/queries.jsonl" >&2
        exit 1
    fi
    echo "$dataset_root/documents.jsonl" >>"$DOCUMENTS_LIST"
    echo "$dataset_root/queries.jsonl" >>"$QUERIES_LIST"
done

if [ "$EXPECTED_RECORDS" = "0" ]; then
    EXPECTED_RECORDS="$(
        python3 - "$CORPUS_ROOT" "$QUERY_REPEAT" "${DATASETS[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
query_repeat = int(sys.argv[2])
datasets = sys.argv[3:]
docs = 0
queries = 0
for dataset in datasets:
    summary_path = root / dataset / 'm150_prepare_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    docs += int(summary['documents'])
    queries += int(summary['queries'])
print(docs + queries * query_repeat)
PY
    )"
fi

COVERAGE_ARGS=""
if [ -f "$COVERAGE_TRAIN_ROOT/candidate_rows.jsonl" ]; then
    COVERAGE_ARGS="$COVERAGE_ARGS --coverage-train-root $COVERAGE_TRAIN_ROOT"
    COVERAGE_ARGS="$COVERAGE_ARGS --coverage-candidate-k 80"
    COVERAGE_ARGS="$COVERAGE_ARGS --coverage-batch-size $COVERAGE_BATCH_SIZE"
    COVERAGE_ARGS="$COVERAGE_ARGS --coverage-every $COVERAGE_EVERY"
    COVERAGE_ARGS="$COVERAGE_ARGS --weight-coverage-recall $COVERAGE_RECALL_WEIGHT"
    COVERAGE_ARGS="$COVERAGE_ARGS --weight-coverage-complement-ce $COVERAGE_COMPLEMENT_WEIGHT"
    COVERAGE_ARGS="$COVERAGE_ARGS --weight-coverage-dense-kl $COVERAGE_DENSE_KL_WEIGHT"
else
    echo "coverage auxiliary disabled; missing $COVERAGE_TRAIN_ROOT" >&2
fi

CANDIDATE_EVAL_ARGS=""
if [ -f "$CANDIDATE_EVAL_ROOT/candidate_rows.jsonl" ]; then
    CANDIDATE_EVAL_ARGS="$CANDIDATE_EVAL_ARGS --candidate-eval-root $CANDIDATE_EVAL_ROOT"
    CANDIDATE_EVAL_ARGS="$CANDIDATE_EVAL_ARGS --candidate-eval-k 80"
else
    echo "candidate eval disabled; missing $CANDIDATE_EVAL_ROOT" >&2
fi

if [ -d "$OUTPUT_DIR" ]; then
    backup="${OUTPUT_DIR}.backup.$(date +%Y%m%d-%H%M%S)"
    echo "existing output directory moved to $backup"
    mv "$OUTPUT_DIR" "$backup"
fi
mkdir -p "$OUTPUT_DIR"

docker rm -f "$SESSION_NAME" >/dev/null 2>&1 || true

docker run --rm \
    --name "$SESSION_NAME" \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" \
    -e HOME=/container-home \
    -v "$CONTAINER_HOME:/container-home" \
    -v "$CLEARML_ENV:/clearml_env.sh:ro" \
    -v "$REPO_ROOT:/workspace" \
    -v "$DIFFSAE_ROOT:/diffsae-codex" \
    -v "$RUNS_ROOT:$RUNS_ROOT" \
    -w /workspace \
    "$IMAGE" \
    bash -lc "
        set -euo pipefail
        source /clearml_env.sh
        export CLEARML_CONFIG_FILE=/container-home/clearml.conf
        export CLEARML_API_ACCESS_KEY='${CLEARML_API_ACCESS_KEY}'
        export CLEARML_API_SECRET_KEY='${CLEARML_API_SECRET_KEY}'
        python3 -m pip install --quiet --user clearml
        export PATH=\"\$HOME/.local/bin:\$PATH\"
        export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
        python3 scripts/research_sae_m130_bm25sae_stage_a_pretrain.py \
            --documents-list '$DOCUMENTS_LIST' \
            --queries-list '$QUERIES_LIST' \
            --output-dir '$OUTPUT_DIR' \
            --run-name '$RUN_NAME' \
            --n-features '$N_FEATURES' \
            --feature-k '$FEATURE_K' \
            --batch-size '$BATCH_SIZE' \
            --epochs '$EPOCHS' \
            --expected-records '$EXPECTED_RECORDS' \
            --query-repeat '$QUERY_REPEAT' \
            --eval-every 250 \
            --save-every 500 \
            --topk-iters '$TOPK_ITERS' \
            --device cuda \
            --clearml-project psql_bm25s_sae/M150 \
            --clearml-task-name '$RUN_NAME' \
            $COVERAGE_ARGS \
            $CANDIDATE_EVAL_ARGS
    " 2>&1 | tee "$LOG_PATH"
