#!/usr/bin/env bash

set -euo pipefail

STAGE_A_RUN="${STAGE_A_RUN:-bm25sae-pplx16384k96-stagea-v2}"
STAGE_B_RUN="${STAGE_B_RUN:-bm25sae-pplx16384k96-stageb-v2}"
SESSION_NAME="${SESSION_NAME:-bm25sae_after_stage_a}"
REPO_ROOT="${REPO_ROOT:-/home/huoju/leask/psql_bm25s_sae}"
DIFFSAE_ROOT="${DIFFSAE_ROOT:-/home/huoju/leask/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-/home/huoju/leask/runs}"
LOG_ROOT="${LOG_ROOT:-/home/huoju/leask/logs}"
CLEARML_ENV="${CLEARML_ENV:-/home/huoju/leask/clearml_env.sh}"
CONTAINER_HOME="${CONTAINER_HOME:-/home/huoju/leask/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

STAGE_A_DIR="$RUNS_ROOT/$STAGE_A_RUN"
STAGE_A_BEST="$STAGE_A_DIR/bm25sae_stagea_best.pt"
STAGE_A_SUMMARY="$STAGE_A_DIR/bm25sae_stagea_summary.json"
EVAL_CORPUS="$RUNS_ROOT/m130-pplx-all-data-eval-corpus"
EVAL_BASELINE="$RUNS_ROOT/bm25sae-pplx-all-data-eval-dense-baseline"
EVAL_CANDIDATES="$RUNS_ROOT/bm25sae-pplx-all-data-eval-candidate-rows"
BM25_CACHE="$EVAL_CORPUS/bm25_index_cache.pkl"
TRAIN_CANDIDATES="$RUNS_ROOT/m130-pplx-all-data-candidate-rows"
STAGE_B_DIR="$RUNS_ROOT/$STAGE_B_RUN"
STAGE_B_EVAL="$RUNS_ROOT/${STAGE_B_RUN}-full-corpus-eval"
LOG_PATH="${LOG_PATH:-$LOG_ROOT/$SESSION_NAME.log}"

mkdir -p "$LOG_ROOT" "$CONTAINER_HOME"

backup_dir() {
    local path="$1"
    if [ -d "$path" ]; then
        local backup="${path}.backup.$(date +%Y%m%d-%H%M%S)"
        echo "existing output directory moved to $backup"
        mv "$path" "$backup"
    fi
}

wait_for_stage_a() {
    echo "waiting for $STAGE_A_SUMMARY"
    while [ ! -f "$STAGE_A_SUMMARY" ]; do
        if ! docker ps --format '{{.Names}}' | grep -qx bm25sae_stagea_pplx16384k96; then
            if ! tmux has-session -t bm25sae_stagea_pplx16384k96 2>/dev/null; then
                echo "Stage A stopped without summary: $STAGE_A_SUMMARY" >&2
                exit 1
            fi
        fi
        sleep 30
    done
    test -f "$STAGE_A_BEST"
    echo "Stage A complete: $STAGE_A_BEST"
}

wait_for_stage_a

backup_dir "$EVAL_BASELINE"
backup_dir "$EVAL_CANDIDATES"
backup_dir "$STAGE_B_DIR"
backup_dir "$STAGE_B_EVAL"
mkdir -p "$EVAL_BASELINE" "$EVAL_CANDIDATES" "$STAGE_B_DIR" "$STAGE_B_EVAL"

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
        python3 -m pip install --quiet --user clearml
        export PATH=\"\$HOME/.local/bin:\$PATH\"
        export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

        python3 scripts/research_sae_m110_full_corpus_index_eval.py \
            --corpus-root $EVAL_CORPUS \
            --output-dir $EVAL_BASELINE \
            --skip-sae \
            --write-rankings \
            --bm25-cache $BM25_CACHE \
            --query-batch-size 64 \
            --device cuda

        python3 scripts/research_sae_m130_build_pplx_candidate_rows.py \
            --embedding-root $EVAL_CORPUS \
            --rankings $EVAL_BASELINE/m110_full_corpus_rankings.jsonl \
            --output-root $EVAL_CANDIDATES \
            --candidate-k 80 \
            --source-top-k 100 \
            --split validation \
            --source-family bm25sae_pplx_eval_candidate_refresh

        python3 scripts/research_sae_m130_bm25sae_stage_b_train.py \
            --train-root $TRAIN_CANDIDATES \
            --eval-root $EVAL_CANDIDATES \
            --output-dir $STAGE_B_DIR \
            --init-checkpoint $STAGE_A_BEST \
            --run-name $STAGE_B_RUN \
            --n-features 16384 \
            --feature-k 96 \
            --steps 5000 \
            --st-after 3500 \
            --batch-size 24 \
            --eval-every 250 \
            --device cuda \
            --clearml-project psql_bm25s_sae/M130 \
            --clearml-task-name $STAGE_B_RUN

        read SAE_WEIGHT BM25_WEIGHT < <(python3 - <<'PY'
import torch
payload = torch.load('$STAGE_B_DIR/bm25sae_stageb_best.pt', map_location='cpu', weights_only=False)
config = payload.get('config') or {}
print(config.get('score_fusion_sae_weight', 1.0), config.get('score_fusion_bm25_weight', 1.0))
PY
)

        python3 scripts/research_sae_m110_full_corpus_index_eval.py \
            --corpus-root $EVAL_CORPUS \
            --checkpoint $STAGE_B_DIR/bm25sae_stageb_best.pt \
            --output-dir $STAGE_B_EVAL \
            --write-rankings \
            --bm25-cache $BM25_CACHE \
            --bm25-rankings-cache $EVAL_BASELINE/m110_full_corpus_rankings.jsonl \
            --score-fusion-sae-weight \"\$SAE_WEIGHT\" \
            --score-fusion-bm25-weight \"\$BM25_WEIGHT\" \
            --query-batch-size 64 \
            --doc-batch-size 2048 \
            --device cuda

        python3 scripts/research_sae_m130_miss_taxonomy.py \
            --rankings $STAGE_B_EVAL/m110_full_corpus_rankings.jsonl \
            --output $STAGE_B_EVAL/bm25sae_miss_taxonomy.json
    " 2>&1 | tee "$LOG_PATH"
