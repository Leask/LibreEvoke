#!/usr/bin/env bash

set -euo pipefail

RUN_NAME="${RUN_NAME:-bm25sae-m160a-pplx16384k96-stagea-v1}"
SESSION_NAME="${SESSION_NAME:-bm25sae_m160a_stagea_pplx16384k96}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/leask/ii42_sae}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
LOG_ROOT="${LOG_ROOT:-/home/huoju/leask/logs}"
CLEARML_ENV="${CLEARML_ENV:-/home/huoju/leask/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-/home/huoju/leask/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
KEEP_CONTAINER="${KEEP_CONTAINER:-0}"
DETACH_DOCKER="${DETACH_DOCKER:-0}"
RESUME_IN_PLACE="${RESUME_IN_PLACE:-0}"
CHECKPOINT_ID="${CHECKPOINT_ID:-$RUN_NAME}"
LINEAGE="${LINEAGE:-fresh Stage-A only}"
EXPERIMENT_STAGE="${EXPERIMENT_STAGE:-Q1-A}"
STAGE_A_OBJECTIVE="${STAGE_A_OBJECTIVE:-retrieval-native sparse pretraining}"

M150_BEIR_ROOT="${M150_BEIR_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
EXTERNAL_PPLX_ROOT="${EXTERNAL_PPLX_ROOT:-$RUNS_ROOT/m130-pplx-all-data-corpus}"
EXTERNAL_SPLIT_ROOT="${EXTERNAL_SPLIT_ROOT:-$RUNS_ROOT/m160a-pplx-source-splits}"
MANIFEST_ROOT="${MANIFEST_ROOT:-$RUNS_ROOT/m160a-broad-neutral-manifest}"
DOCUMENTS_LIST="${DOCUMENTS_LIST:-$MANIFEST_ROOT/documents.files}"
QUERIES_LIST="${QUERIES_LIST:-$MANIFEST_ROOT/queries.files}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNS_ROOT/$RUN_NAME}"
LOG_PATH="${LOG_PATH:-$LOG_ROOT/$SESSION_NAME.log}"
CANDIDATE_EVAL_ROOT="${CANDIDATE_EVAL_ROOT:-$RUNS_ROOT/bm25sae-pplx-all-data-eval-candidate-rows}"
COVERAGE_TRAIN_ROOT="${COVERAGE_TRAIN_ROOT:-}"

BATCH_SIZE="${BATCH_SIZE:-384}"
EPOCHS="${EPOCHS:-2}"
QUERY_REPEAT="${QUERY_REPEAT:-2}"
FEATURE_K="${FEATURE_K:-96}"
N_FEATURES="${N_FEATURES:-16384}"
TOPK_ITERS="${TOPK_ITERS:-24}"
TOPK_IMPL="${TOPK_IMPL:-sigmoid}"
LR="${LR:-2.0e-4}"
WEIGHT_RECONSTRUCTION="${WEIGHT_RECONSTRUCTION:-1.0}"
WEIGHT_COSINE="${WEIGHT_COSINE:-0.25}"
WEIGHT_NEIGHBORHOOD_KL="${WEIGHT_NEIGHBORHOOD_KL:-0.5}"
WEIGHT_NEIGHBORHOOD_MSE="${WEIGHT_NEIGHBORHOOD_MSE:-0.1}"
WEIGHT_ACTIVATION_L1="${WEIGHT_ACTIVATION_L1:-1.0e-5}"
WEIGHT_FANOUT="${WEIGHT_FANOUT:-0.05}"
MAX_BATCH_DF="${MAX_BATCH_DF:-0.08}"
TEACHER_TEMPERATURE="${TEACHER_TEMPERATURE:-0.05}"
STUDENT_TEMPERATURE="${STUDENT_TEMPERATURE:-0.05}"
TAU_START="${TAU_START:-1.0}"
TAU_END="${TAU_END:-0.35}"
STRAIGHT_THROUGH_AFTER_FRAC="${STRAIGHT_THROUGH_AFTER_FRAC:-0.8}"
AMP_DTYPE="${AMP_DTYPE:-bf16}"
MATMUL_PRECISION="${MATMUL_PRECISION:-high}"
OPTIMIZER_FUSED="${OPTIMIZER_FUSED:-auto}"
TORCH_COMPILE="${TORCH_COMPILE:-on}"
TORCH_COMPILE_MODE="${TORCH_COMPILE_MODE:-reduce-overhead}"
TORCH_COMPILE_SCOPE="${TORCH_COMPILE_SCOPE:-sae}"
EVAL_EVERY="${EVAL_EVERY:-500}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
MAX_STEPS="${MAX_STEPS:-0}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"
COVERAGE_CANDIDATE_K="${COVERAGE_CANDIDATE_K:-80}"
COVERAGE_MAX_ROWS="${COVERAGE_MAX_ROWS:-0}"
COVERAGE_BATCH_SIZE="${COVERAGE_BATCH_SIZE:-24}"
COVERAGE_EVERY="${COVERAGE_EVERY:-4}"
COVERAGE_START_FRAC="${COVERAGE_START_FRAC:-0.05}"
COVERAGE_TEMPERATURE="${COVERAGE_TEMPERATURE:-0.2}"
COVERAGE_DISTILL_TEMPERATURE="${COVERAGE_DISTILL_TEMPERATURE:-1.0}"
WEIGHT_COVERAGE_RECALL="${WEIGHT_COVERAGE_RECALL:-0.0}"
WEIGHT_COVERAGE_COMPLEMENT_CE="${WEIGHT_COVERAGE_COMPLEMENT_CE:-0.0}"
WEIGHT_COVERAGE_DENSE_KL="${WEIGHT_COVERAGE_DENSE_KL:-0.0}"
WEIGHT_FIRST_POSITIVE="${WEIGHT_FIRST_POSITIVE:-0.0}"
WEIGHT_COVERAGE_OLD_PAIRWISE="${WEIGHT_COVERAGE_OLD_PAIRWISE:-0.0}"
FIRST_POSITIVE_TEMPERATURE="${FIRST_POSITIVE_TEMPERATURE:-0.2}"
FIRST_POSITIVE_LATE_RANK="${FIRST_POSITIVE_LATE_RANK:-20}"
FIRST_POSITIVE_LATE_MULTIPLIER="${FIRST_POSITIVE_LATE_MULTIPLIER:-2.0}"
COVERAGE_PAIRWISE_TEMPERATURE="${COVERAGE_PAIRWISE_TEMPERATURE:-1.0}"
COVERAGE_PAIRWISE_OLD_ONLY_ONLY="${COVERAGE_PAIRWISE_OLD_ONLY_ONLY:-0}"
COVERAGE_OLD_ONLY_MULTIPLIER="${COVERAGE_OLD_ONLY_MULTIPLIER:-1.0}"
COVERAGE_BRIDGE_HEAVY_MULTIPLIER="${COVERAGE_BRIDGE_HEAVY_MULTIPLIER:-1.0}"
COVERAGE_BRIDGE_LOSS_RATIO_MULTIPLIER="${COVERAGE_BRIDGE_LOSS_RATIO_MULTIPLIER:-0.0}"
COVERAGE_ROW_WEIGHT_MAX="${COVERAGE_ROW_WEIGHT_MAX:-8.0}"
BEIR_REPEAT="${BEIR_REPEAT:-1}"
WIKIPEDIA_REPEAT="${WIKIPEDIA_REPEAT:-16}"
ARXIV_REPEAT="${ARXIV_REPEAT:-16}"
PUBMED_REPEAT="${PUBMED_REPEAT:-16}"
EXTERNAL_BEIR_REPEAT="${EXTERNAL_BEIR_REPEAT:-4}"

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

python3 "$REPO_ROOT/scripts/research_sae_m160a_build_stage_a_manifest.py" \
    --m150-beir-root "$M150_BEIR_ROOT" \
    --external-pplx-root "$EXTERNAL_PPLX_ROOT" \
    --external-split-root "$EXTERNAL_SPLIT_ROOT" \
    --output-root "$MANIFEST_ROOT" \
    --beir-repeat "$BEIR_REPEAT" \
    --wikipedia-repeat "$WIKIPEDIA_REPEAT" \
    --arxiv-repeat "$ARXIV_REPEAT" \
    --pubmed-repeat "$PUBMED_REPEAT" \
    --external-beir-repeat "$EXTERNAL_BEIR_REPEAT" \
    --query-repeat "$QUERY_REPEAT" \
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

CANDIDATE_EVAL_ARGS=""
if [ -f "$CANDIDATE_EVAL_ROOT/candidate_rows.jsonl" ] \
    && [ -f "$CANDIDATE_EVAL_ROOT/queries.jsonl" ] \
    && [ -f "$CANDIDATE_EVAL_ROOT/documents.jsonl" ]; then
    CANDIDATE_EVAL_ARGS="$CANDIDATE_EVAL_ARGS --candidate-eval-root $CANDIDATE_EVAL_ROOT"
    CANDIDATE_EVAL_ARGS="$CANDIDATE_EVAL_ARGS --candidate-eval-k 80"
else
    echo "candidate eval disabled; incomplete $CANDIDATE_EVAL_ROOT" >&2
fi

COVERAGE_ARGS=""
if [ -n "$COVERAGE_TRAIN_ROOT" ]; then
    if [ -f "$COVERAGE_TRAIN_ROOT/candidate_rows.jsonl" ] \
        && [ -f "$COVERAGE_TRAIN_ROOT/queries.jsonl" ] \
        && [ -f "$COVERAGE_TRAIN_ROOT/documents.jsonl" ]; then
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-train-root $COVERAGE_TRAIN_ROOT"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-candidate-k $COVERAGE_CANDIDATE_K"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-max-rows $COVERAGE_MAX_ROWS"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-batch-size $COVERAGE_BATCH_SIZE"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-every $COVERAGE_EVERY"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-start-frac $COVERAGE_START_FRAC"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-temperature $COVERAGE_TEMPERATURE"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-distill-temperature $COVERAGE_DISTILL_TEMPERATURE"
        COVERAGE_ARGS="$COVERAGE_ARGS --weight-coverage-recall $WEIGHT_COVERAGE_RECALL"
        COVERAGE_ARGS="$COVERAGE_ARGS --weight-coverage-complement-ce $WEIGHT_COVERAGE_COMPLEMENT_CE"
        COVERAGE_ARGS="$COVERAGE_ARGS --weight-coverage-dense-kl $WEIGHT_COVERAGE_DENSE_KL"
        COVERAGE_ARGS="$COVERAGE_ARGS --weight-first-positive $WEIGHT_FIRST_POSITIVE"
        COVERAGE_ARGS="$COVERAGE_ARGS --weight-coverage-old-pairwise $WEIGHT_COVERAGE_OLD_PAIRWISE"
        COVERAGE_ARGS="$COVERAGE_ARGS --first-positive-temperature $FIRST_POSITIVE_TEMPERATURE"
        COVERAGE_ARGS="$COVERAGE_ARGS --first-positive-late-rank $FIRST_POSITIVE_LATE_RANK"
        COVERAGE_ARGS="$COVERAGE_ARGS --first-positive-late-multiplier $FIRST_POSITIVE_LATE_MULTIPLIER"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-pairwise-temperature $COVERAGE_PAIRWISE_TEMPERATURE"
        if [ "$COVERAGE_PAIRWISE_OLD_ONLY_ONLY" = "1" ] \
            || [ "$COVERAGE_PAIRWISE_OLD_ONLY_ONLY" = "true" ] \
            || [ "$COVERAGE_PAIRWISE_OLD_ONLY_ONLY" = "yes" ]; then
            COVERAGE_ARGS="$COVERAGE_ARGS --coverage-pairwise-old-only-only"
        fi
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-old-only-multiplier $COVERAGE_OLD_ONLY_MULTIPLIER"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-bridge-heavy-multiplier $COVERAGE_BRIDGE_HEAVY_MULTIPLIER"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-bridge-loss-ratio-multiplier $COVERAGE_BRIDGE_LOSS_RATIO_MULTIPLIER"
        COVERAGE_ARGS="$COVERAGE_ARGS --coverage-row-weight-max $COVERAGE_ROW_WEIGHT_MAX"
    else
        echo "coverage train disabled; incomplete $COVERAGE_TRAIN_ROOT" >&2
    fi
fi

MAX_STEPS_ARGS=""
if [ "$MAX_STEPS" != "0" ]; then
    MAX_STEPS_ARGS="--max-steps $MAX_STEPS"
fi

RESUME_ARGS=""
if [ -n "$RESUME_CHECKPOINT" ]; then
    if [ ! -f "$RESUME_CHECKPOINT" ]; then
        echo "missing resume checkpoint: $RESUME_CHECKPOINT" >&2
        exit 1
    fi
    RESUME_ARGS="--resume-checkpoint $RESUME_CHECKPOINT"
fi

if [ -d "$OUTPUT_DIR" ] && [ "$RESUME_IN_PLACE" != "1" ]; then
    backup="${OUTPUT_DIR}.backup.$(date +%Y%m%d-%H%M%S)"
    echo "existing output directory moved to $backup"
    mv "$OUTPUT_DIR" "$backup"
fi
mkdir -p "$OUTPUT_DIR"

docker rm -f "$SESSION_NAME" >/dev/null 2>&1 || true

DOCKER_RM_ARGS=()
if [ "$KEEP_CONTAINER" != "1" ]; then
    DOCKER_RM_ARGS=(--rm)
fi

run_container() {
    docker run "$@" \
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
            --checkpoint-id '$CHECKPOINT_ID' \
            --lineage '$LINEAGE' \
            --experiment-stage '$EXPERIMENT_STAGE' \
            --stage-a-objective '$STAGE_A_OBJECTIVE' \
            --n-features '$N_FEATURES' \
            --feature-k '$FEATURE_K' \
            --batch-size '$BATCH_SIZE' \
            --lr '$LR' \
            --weight-reconstruction '$WEIGHT_RECONSTRUCTION' \
            --weight-cosine '$WEIGHT_COSINE' \
            --weight-neighborhood-kl '$WEIGHT_NEIGHBORHOOD_KL' \
            --weight-neighborhood-mse '$WEIGHT_NEIGHBORHOOD_MSE' \
            --weight-activation-l1 '$WEIGHT_ACTIVATION_L1' \
            --weight-fanout '$WEIGHT_FANOUT' \
            --max-batch-df '$MAX_BATCH_DF' \
            --teacher-temperature '$TEACHER_TEMPERATURE' \
            --student-temperature '$STUDENT_TEMPERATURE' \
            --epochs '$EPOCHS' \
            --expected-records '$EXPECTED_RECORDS' \
            --query-repeat '$QUERY_REPEAT' \
            --tau-start '$TAU_START' \
            --tau-end '$TAU_END' \
            --straight-through-after-frac '$STRAIGHT_THROUGH_AFTER_FRAC' \
            --eval-every '$EVAL_EVERY' \
            --save-every '$SAVE_EVERY' \
            --topk-impl '$TOPK_IMPL' \
            --topk-iters '$TOPK_ITERS' \
            --amp-dtype '$AMP_DTYPE' \
            --matmul-precision '$MATMUL_PRECISION' \
            --optimizer-fused '$OPTIMIZER_FUSED' \
            --torch-compile '$TORCH_COMPILE' \
            --torch-compile-mode '$TORCH_COMPILE_MODE' \
            --torch-compile-scope '$TORCH_COMPILE_SCOPE' \
            --device cuda \
            --clearml-project ii42_sae/M160 \
            --clearml-task-name '$RUN_NAME' \
            $MAX_STEPS_ARGS \
            $RESUME_ARGS \
            $COVERAGE_ARGS \
            $CANDIDATE_EVAL_ARGS
    "
}

set +e
if [ "$DETACH_DOCKER" = "1" ]; then
    container_id="$(run_container -d "${DOCKER_RM_ARGS[@]}" 2>&1)"
    docker_create_status="$?"
    if [ "$docker_create_status" != "0" ]; then
        echo "$container_id" | tee "$LOG_PATH"
        echo "docker create exit status: $docker_create_status" | tee -a "$LOG_PATH"
        exit "$docker_create_status"
    fi
    echo "docker container id: $container_id" | tee "$LOG_PATH"
    docker logs -f "$SESSION_NAME" 2>&1 | tee -a "$LOG_PATH" &
    logs_pid="$!"
    docker wait "$SESSION_NAME" > "$OUTPUT_DIR/docker_exit_status.txt"
    docker_wait_status="$?"
    docker_status="125"
    if [ -s "$OUTPUT_DIR/docker_exit_status.txt" ]; then
        docker_status="$(cat "$OUTPUT_DIR/docker_exit_status.txt")"
    fi
    wait "$logs_pid" >/dev/null 2>&1
    logs_status="$?"
    set -e
    {
        echo "docker wait status: $docker_wait_status"
        echo "docker exit status: $docker_status"
        echo "docker logs status: $logs_status"
    } | tee -a "$LOG_PATH"
    exit "$docker_status"
else
    run_container "${DOCKER_RM_ARGS[@]}" 2>&1 | tee "$LOG_PATH"
    pipeline_status=("${PIPESTATUS[@]}")
    set -e
    docker_status="${pipeline_status[0]}"
    tee_status="${pipeline_status[1]:-0}"
    {
        echo "docker exit status: $docker_status"
        echo "tee exit status: $tee_status"
    } | tee -a "$LOG_PATH"
    exit "$docker_status"
fi
