#!/usr/bin/env bash

set -euo pipefail

WORKSPACE="${WORKSPACE:-/home/huoju/Work/II-42-dev}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
CONTAINER_HOME="${CONTAINER_HOME:-$REMOTE_ROOT/container-home}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

BASE_CHECKPOINT="${BASE_CHECKPOINT:-$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt}"
REFERENCE_CHECKPOINT="${REFERENCE_CHECKPOINT:-$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_step12000.pt}"
TRAIN_CORPUS="${TRAIN_CORPUS:-$RUNS_ROOT/ii42-m160a-stageb-direct-c6-official-dense-miss-v1-candidate-rows}"
EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
EVAL_BM25_CACHE="${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"

RUN_ROOT="${RUN_ROOT:-$RUNS_ROOT/ii42-m160a-stage-d-v1}"
C7_ROOT="${C7_ROOT:-$RUN_ROOT/sae_c7_rows}"
REPORT_ROOT="${REPORT_ROOT:-$RUN_ROOT/_report}"
D0_EVAL_JSON="${D0_EVAL_JSON:-$RUNS_ROOT/ii42-m160a-next-fixed-eval-v1/b2-recall020-broad-step12000/rep01/m110_full_corpus_index_eval.json}"
D0_FOLLOWUP_JSON="${D0_FOLLOWUP_JSON:-$RUNS_ROOT/ii42-m160a-next-geometry-v1/followup/b2-recall020-broad-step12000/m160_followup_geometry_probe.json}"
HELDOUT_EVAL="${HELDOUT_EVAL:-$RUNS_ROOT/p4-safe-rerank-v1/P4a-linear-boost-lambda020/heldout_eval.json}"
HELDOUT_CORPUS_ROOT="${HELDOUT_CORPUS_ROOT:-$RUNS_ROOT/ii42-m160a-next-pre7-clean-full-corpus-input-v1}"

MODE="${MODE:-all}"
SESSION="${SESSION:-ii42_m160a_stage_d_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

STEPS="${STEPS:-9000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
CANDIDATE_K="${CANDIDATE_K:-192}"
SAVE_CHECKPOINT_STEPS="${SAVE_CHECKPOINT_STEPS:-1000,3000,6000,9000}"
FULL_EVAL_TOP_K="${FULL_EVAL_TOP_K:-1000}"
RUN_D4="${RUN_D4:-0}"
RUN_D5="${RUN_D5:-0}"
DEVICE="${DEVICE:-cuda}"

DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
SAE_WEIGHT="${SAE_WEIGHT:-1.0}"
BM25_WEIGHT="${BM25_WEIGHT:-0.45}"

mkdir -p "$RUN_ROOT" "$REPORT_ROOT" "$LOG_ROOT" "$CONTAINER_HOME"

variant_args() {
    local variant="$1"
    case "$variant" in
        d1)
            printf '%s\n' \
                "--loss-sae-ce 1.0 --loss-boundary 0.0 --loss-recall 0.2 --loss-atom-margin 0.0 --loss-noharm 0.2"
            ;;
        d2)
            printf '%s\n' \
                "--loss-sae-ce 1.0 --loss-boundary 0.5 --loss-recall 0.2 --loss-atom-margin 0.0 --loss-noharm 0.2"
            ;;
        d3)
            printf '%s\n' \
                "--loss-sae-ce 1.0 --loss-boundary 0.5 --loss-recall 0.2 --loss-atom-margin 0.2 --loss-noharm 0.2"
            ;;
        d4)
            printf '%s\n' \
                "--loss-sae-ce 1.0 --loss-boundary 0.75 --loss-recall 0.2 --loss-atom-margin 0.0 --loss-noharm 0.2 --compressible-1000-weight 0.3"
            ;;
        d5)
            printf '%s\n' \
                "--loss-sae-ce 1.0 --loss-boundary 0.5 --loss-recall 0.2 --loss-atom-margin 0.2 --loss-noharm 0.4"
            ;;
        *)
            echo "unknown variant: $variant" >&2
            return 1
            ;;
    esac
}

run_in_container() {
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
        -e PYTHONPATH=/workspace/scripts:/diffsae-codex/src \
        -e WORKSPACE="$WORKSPACE" \
        -e BASE_CHECKPOINT="$BASE_CHECKPOINT" \
        -e REFERENCE_CHECKPOINT="$REFERENCE_CHECKPOINT" \
        -e TRAIN_CORPUS="$TRAIN_CORPUS" \
        -e EVAL_CORPUS="$EVAL_CORPUS" \
        -e EVAL_BM25_CACHE="$EVAL_BM25_CACHE" \
        -e RUN_ROOT="$RUN_ROOT" \
        -e C7_ROOT="$C7_ROOT" \
        -e REPORT_ROOT="$REPORT_ROOT" \
        -e D0_EVAL_JSON="$D0_EVAL_JSON" \
        -e D0_FOLLOWUP_JSON="$D0_FOLLOWUP_JSON" \
        -e HELDOUT_EVAL="$HELDOUT_EVAL" \
        -e HELDOUT_CORPUS_ROOT="$HELDOUT_CORPUS_ROOT" \
        -e MODE="$MODE" \
        -e STEPS="$STEPS" \
        -e EVAL_EVERY="$EVAL_EVERY" \
        -e BATCH_SIZE="$BATCH_SIZE" \
        -e EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE" \
        -e CANDIDATE_K="$CANDIDATE_K" \
        -e SAVE_CHECKPOINT_STEPS="$SAVE_CHECKPOINT_STEPS" \
        -e FULL_EVAL_TOP_K="$FULL_EVAL_TOP_K" \
        -e RUN_D4="$RUN_D4" \
        -e RUN_D5="$RUN_D5" \
        -e DEVICE="$DEVICE" \
        -e DOC_ACTIVE_K="$DOC_ACTIVE_K" \
        -e QUERY_ACTIVE_K="$QUERY_ACTIVE_K" \
        -e MAX_DF_RATIO="$MAX_DF_RATIO" \
        -e SAE_WEIGHT="$SAE_WEIGHT" \
        -e BM25_WEIGHT="$BM25_WEIGHT" \
        -v "$CONTAINER_HOME":/container-home \
        -v "$WORKSPACE":/workspace \
        -v "$DIFFSAE_DIR":/diffsae-codex \
        -v "$REMOTE_ROOT":"$REMOTE_ROOT" \
        -w /workspace \
        "$IMAGE" \
        bash -s <<'CONTAINER_SCRIPT'
set -euo pipefail

run_preflight() {
    python3 scripts/research_sae_stage_d_preflight.py \
        --checkpoint "$BASE_CHECKPOINT" \
        --reference-checkpoint "$REFERENCE_CHECKPOINT" \
        --output "$REPORT_ROOT/stage_d_checkpoint_preflight.json"
}

run_build_c7() {
    if [[ -s "$C7_ROOT/stage_d_c7_summary.json" ]]; then
        echo "[stage-d] reusing C7 rows at $C7_ROOT"
        return
    fi
    python3 scripts/research_sae_stage_d_build_c7.py \
        --corpus-root "$TRAIN_CORPUS" \
        --checkpoint "$BASE_CHECKPOINT" \
        --output-root "$C7_ROOT" \
        --top-k 1000 \
        --candidate-k "$CANDIDATE_K" \
        --doc-active-k "$DOC_ACTIVE_K" \
        --query-active-k "$QUERY_ACTIVE_K" \
        --max-df-ratio "$MAX_DF_RATIO" \
        --device "$DEVICE"
}

variant_args() {
    case "$1" in
        d1) echo "--loss-sae-ce 1.0 --loss-boundary 0.0 --loss-recall 0.2 --loss-atom-margin 0.0 --loss-noharm 0.2" ;;
        d2) echo "--loss-sae-ce 1.0 --loss-boundary 0.5 --loss-recall 0.2 --loss-atom-margin 0.0 --loss-noharm 0.2" ;;
        d3) echo "--loss-sae-ce 1.0 --loss-boundary 0.5 --loss-recall 0.2 --loss-atom-margin 0.2 --loss-noharm 0.2" ;;
        d4) echo "--loss-sae-ce 1.0 --loss-boundary 0.75 --loss-recall 0.2 --loss-atom-margin 0.0 --loss-noharm 0.2 --compressible-1000-weight 0.3" ;;
        d5) echo "--loss-sae-ce 1.0 --loss-boundary 0.5 --loss-recall 0.2 --loss-atom-margin 0.2 --loss-noharm 0.4" ;;
        *) echo "unknown variant $1" >&2; return 1 ;;
    esac
}

run_train_variant() {
    local variant="$1"
    local run_name="ii42-m160a-stage-d-${variant}-v1"
    local output_dir="$RUN_ROOT/$variant"
    local args
    args="$(variant_args "$variant")"
    if [[ -s "$output_dir/bm25sae_stageb_best.pt" ]]; then
        echo "[stage-d] reusing trained $variant at $output_dir"
        return
    fi
    mkdir -p "$output_dir"
    python3 scripts/research_sae_stage_d_train.py \
        --train-root "$C7_ROOT" \
        --eval-root "$C7_ROOT" \
        --output-dir "$output_dir" \
        --init-checkpoint "$BASE_CHECKPOINT" \
        --run-name "$run_name" \
        --candidate-k "$CANDIDATE_K" \
        --n-features 16384 \
        --feature-k 96 \
        --steps "$STEPS" \
        --st-after 1 \
        --batch-size "$BATCH_SIZE" \
        --eval-batch-size "$EVAL_BATCH_SIZE" \
        --eval-every "$EVAL_EVERY" \
        --save-checkpoint-steps "$SAVE_CHECKPOINT_STEPS" \
        --initial-sae-scale "$SAE_WEIGHT" \
        --initial-bm25-scale "$BM25_WEIGHT" \
        --device "$DEVICE" \
        $args
}

run_full_eval() {
    local variant="$1"
    local checkpoint="$RUN_ROOT/$variant/bm25sae_stageb_best.pt"
    local output_dir="$RUN_ROOT/${variant}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
    if [[ -s "$output_dir/m110_full_corpus_index_eval.json" && -s "$output_dir/m110_full_corpus_rankings.jsonl" ]]; then
        echo "[stage-d] reusing full eval $variant at $output_dir"
        return
    fi
    mkdir -p "$output_dir"
    python3 scripts/research_sae_m110_full_corpus_index_eval.py \
        --corpus-root "$EVAL_CORPUS" \
        --checkpoint "$checkpoint" \
        --output-dir "$output_dir" \
        --top-k "$FULL_EVAL_TOP_K" \
        --write-rankings \
        --bm25-cache "$EVAL_BM25_CACHE" \
        --score-fusion-sae-weight "$SAE_WEIGHT" \
        --score-fusion-bm25-weight "$BM25_WEIGHT" \
        --doc-active-k "$DOC_ACTIVE_K" \
        --query-active-k "$QUERY_ACTIVE_K" \
        --max-df-ratio "$MAX_DF_RATIO" \
        --query-batch-size 64 \
        --doc-batch-size 2048 \
        --device "$DEVICE"
}

run_followup() {
    local variant="$1"
    local checkpoint="$RUN_ROOT/$variant/bm25sae_stageb_best.pt"
    local eval_dir="$RUN_ROOT/${variant}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
    local output_dir="$RUN_ROOT/${variant}_followup"
    if [[ -s "$output_dir/m160_followup_geometry_probe.json" ]]; then
        echo "[stage-d] reusing followup $variant at $output_dir"
        return
    fi
    mkdir -p "$output_dir"
    python3 scripts/research_sae_m160_followup_geometry_probe.py \
        --corpus-root "$EVAL_CORPUS" \
        --checkpoint "$checkpoint" \
        --rankings "$eval_dir/m110_full_corpus_rankings.jsonl" \
        --output-dir "$output_dir" \
        --checkpoint-name "stage-d-$variant" \
        --doc-active-k "$DOC_ACTIVE_K" \
        --query-active-k "$QUERY_ACTIVE_K" \
        --max-df-ratio "$MAX_DF_RATIO" \
        --top-k 1000 \
        --report-ks 20 100 200 500 1000 \
        --query-batch-size 64 \
        --doc-batch-size 2048 \
        --device "$DEVICE"
}

run_heldout_eval() {
    local variant="$1"
    local checkpoint="$RUN_ROOT/$variant/bm25sae_stageb_best.pt"
    for dataset in fiqa nfcorpus quora; do
        local corpus="$HELDOUT_CORPUS_ROOT/$dataset"
        local output_dir="$RUN_ROOT/${variant}_heldout_top1000/$dataset"
        if [[ -s "$output_dir/m110_full_corpus_index_eval.json" && -s "$output_dir/m110_full_corpus_rankings.jsonl" ]]; then
            echo "[stage-d] reusing heldout eval $variant/$dataset at $output_dir"
            continue
        fi
        mkdir -p "$output_dir"
        python3 scripts/research_sae_m110_full_corpus_index_eval.py \
            --corpus-root "$corpus" \
            --checkpoint "$checkpoint" \
            --output-dir "$output_dir" \
            --top-k 1000 \
            --write-rankings \
            --bm25-cache "$corpus/bm25_index_cache.pkl" \
            --score-fusion-sae-weight "$SAE_WEIGHT" \
            --score-fusion-bm25-weight "$BM25_WEIGHT" \
            --doc-active-k "$DOC_ACTIVE_K" \
            --query-active-k "$QUERY_ACTIVE_K" \
            --max-df-ratio "$MAX_DF_RATIO" \
            --query-batch-size 64 \
            --doc-batch-size 2048 \
            --device "$DEVICE"
    done
}

run_report() {
    local report_args=(
        --heldout-eval "$HELDOUT_EVAL"
        --output-dir "$REPORT_ROOT"
        --d0 "D0=$D0_EVAL_JSON=$D0_FOLLOWUP_JSON"
    )
    for variant in d1 d2 d3 d4 d5; do
        local eval_dir="$RUN_ROOT/${variant}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
        local followup="$RUN_ROOT/${variant}_followup/m160_followup_geometry_probe.json"
        local heldout_dir="$RUN_ROOT/${variant}_heldout_top1000"
        local heldout_rankings="$heldout_dir/fiqa/m110_full_corpus_rankings.jsonl,$heldout_dir/nfcorpus/m110_full_corpus_rankings.jsonl,$heldout_dir/quora/m110_full_corpus_rankings.jsonl"
        if [[ \
            -s "$eval_dir/m110_full_corpus_index_eval.json" \
            && -s "$heldout_dir/fiqa/m110_full_corpus_rankings.jsonl" \
            && -s "$heldout_dir/nfcorpus/m110_full_corpus_rankings.jsonl" \
            && -s "$heldout_dir/quora/m110_full_corpus_rankings.jsonl" \
        ]]; then
            report_args+=(
                --run "$variant=$eval_dir/m110_full_corpus_index_eval.json=$heldout_rankings=$followup"
            )
        fi
    done
    python3 scripts/research_sae_stage_d_report.py "${report_args[@]}"
}

case "$MODE" in
    preflight)
        run_preflight
        ;;
    build)
        run_preflight
        run_build_c7
        ;;
    d1|d2|d3|d4|d5)
        run_preflight
        run_build_c7
        run_train_variant "$MODE"
        run_full_eval "$MODE"
        run_followup "$MODE"
        run_heldout_eval "$MODE"
        run_report
        ;;
    report)
        run_report
        ;;
    all)
        run_preflight
        run_build_c7
        for variant in d1 d2 d3; do
            run_train_variant "$variant"
            run_full_eval "$variant"
            run_followup "$variant"
            run_heldout_eval "$variant"
            run_report
        done
        if [[ "$RUN_D4" == "1" ]]; then
            run_train_variant d4
            run_full_eval d4
            run_followup d4
            run_heldout_eval d4
            run_report
        fi
        if [[ "$RUN_D5" == "1" ]]; then
            run_train_variant d5
            run_full_eval d5
            run_followup d5
            run_heldout_eval d5
            run_report
        fi
        ;;
    *)
        echo "unsupported MODE=$MODE" >&2
        exit 1
        ;;
esac
CONTAINER_SCRIPT
}

run_in_container 2>&1 | tee "$LOG"
