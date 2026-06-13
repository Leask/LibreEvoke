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
STAGE_D_ROOT="${STAGE_D_ROOT:-$RUNS_ROOT/ii42-m160a-stage-d-v1}"
RUN_ROOT="${RUN_ROOT:-$RUNS_ROOT/ii42-m160a-stage-d1-v1}"
STAGE_D1_SOURCE_ROOT="${STAGE_D1_SOURCE_ROOT:-$RUNS_ROOT/ii42-m160a-stage-d1-lowcost-v1}"
STAGE_D1_INTERP_SOURCE_ROOT="${STAGE_D1_INTERP_SOURCE_ROOT:-$STAGE_D1_SOURCE_ROOT}"
C7_ROOT="${C7_ROOT:-$STAGE_D_ROOT/sae_c7_rows}"
REPORT_ROOT="${REPORT_ROOT:-$RUN_ROOT/_report}"

EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/ii42-m160a-stage-d1-m150-subset-q500-eval-corpus-v1}"
EVAL_BM25_CACHE="${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"
D0_EVAL_JSON="${D0_EVAL_JSON:-$RUNS_ROOT/ii42-m160a-next-fixed-eval-v1/b2-recall020-broad-step12000/rep01/m110_full_corpus_index_eval.json}"
D0_FOLLOWUP_JSON="${D0_FOLLOWUP_JSON:-$RUNS_ROOT/ii42-m160a-next-geometry-v1/followup/b2-recall020-broad-step12000/m160_followup_geometry_probe.json}"
HELDOUT_EVAL="${HELDOUT_EVAL:-$RUNS_ROOT/p4-safe-rerank-v1/P4a-linear-boost-lambda020/heldout_eval.json}"
HELDOUT_CORPUS_ROOT="${HELDOUT_CORPUS_ROOT:-$RUNS_ROOT/ii42-m160a-next-pre7-clean-full-corpus-input-v1}"
FRAGILE_QUERY_IDS="${FRAGILE_QUERY_IDS:-}"
D10_INIT_CHECKPOINT="${D10_INIT_CHECKPOINT:-$RUN_ROOT/interpolations/d0_d7_a020/bm25sae_stageb_best.pt}"

MODE="${MODE:-lowcost}"
SESSION="${SESSION:-ii42_m160a_stage_d1_v1}"
CONTAINER="${CONTAINER:-$SESSION}"
LOG="${LOG:-$LOG_ROOT/$SESSION.log}"

SWEEP_VARIANTS="${SWEEP_VARIANTS:-d1,d2,d3}"
SWEEP_STEPS="${SWEEP_STEPS:-1000,3000,6000,9000}"
INTERP_TARGETS="${INTERP_TARGETS:-d2,d3}"
INTERP_ALPHAS="${INTERP_ALPHAS:-0.10,0.20,0.30,0.40,0.50,0.70}"

STEPS="${STEPS:-9000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-32}"
LR="${LR:-5.0e-5}"
CANDIDATE_K="${CANDIDATE_K:-192}"
SAVE_CHECKPOINT_STEPS="${SAVE_CHECKPOINT_STEPS:-1000,3000,6000,9000}"
FULL_EVAL_TOP_K="${FULL_EVAL_TOP_K:-1000}"
DEVICE="${DEVICE:-cuda}"
HELDOUT_QUORA_DEVICE="${HELDOUT_QUORA_DEVICE:-cpu}"

DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
SAE_WEIGHT="${SAE_WEIGHT:-1.0}"
BM25_WEIGHT="${BM25_WEIGHT:-0.45}"
EVAL_DOC_BATCH_SIZE="${EVAL_DOC_BATCH_SIZE:-2048}"
EVAL_QUERY_BATCH_SIZE="${EVAL_QUERY_BATCH_SIZE:-64}"
EVAL_SPARSE_SEARCH_BATCH_SIZE="${EVAL_SPARSE_SEARCH_BATCH_SIZE:-256}"
FULL_EVAL_BM25_RANKINGS_CACHE="${FULL_EVAL_BM25_RANKINGS_CACHE:-}"
HELDOUT_BM25_RANKINGS_CACHE_ROOT="${HELDOUT_BM25_RANKINGS_CACHE_ROOT:-}"
REUSE_EXTERNAL_EVALS="${REUSE_EXTERNAL_EVALS:-1}"
EVAL_D0="${EVAL_D0:-0}"

mkdir -p "$RUN_ROOT" "$REPORT_ROOT" "$LOG_ROOT" "$CONTAINER_HOME"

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
        -e STAGE_D_ROOT="$STAGE_D_ROOT" \
        -e RUN_ROOT="$RUN_ROOT" \
        -e STAGE_D1_SOURCE_ROOT="$STAGE_D1_SOURCE_ROOT" \
        -e STAGE_D1_INTERP_SOURCE_ROOT="$STAGE_D1_INTERP_SOURCE_ROOT" \
        -e C7_ROOT="$C7_ROOT" \
        -e REPORT_ROOT="$REPORT_ROOT" \
        -e EVAL_CORPUS="$EVAL_CORPUS" \
        -e EVAL_BM25_CACHE="$EVAL_BM25_CACHE" \
        -e D0_EVAL_JSON="$D0_EVAL_JSON" \
        -e D0_FOLLOWUP_JSON="$D0_FOLLOWUP_JSON" \
        -e HELDOUT_EVAL="$HELDOUT_EVAL" \
        -e HELDOUT_CORPUS_ROOT="$HELDOUT_CORPUS_ROOT" \
        -e FRAGILE_QUERY_IDS="$FRAGILE_QUERY_IDS" \
        -e D10_INIT_CHECKPOINT="$D10_INIT_CHECKPOINT" \
        -e MODE="$MODE" \
        -e SWEEP_VARIANTS="$SWEEP_VARIANTS" \
        -e SWEEP_STEPS="$SWEEP_STEPS" \
        -e INTERP_TARGETS="$INTERP_TARGETS" \
        -e INTERP_ALPHAS="$INTERP_ALPHAS" \
        -e STEPS="$STEPS" \
        -e EVAL_EVERY="$EVAL_EVERY" \
        -e BATCH_SIZE="$BATCH_SIZE" \
        -e EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE" \
        -e CANDIDATE_K="$CANDIDATE_K" \
        -e SAVE_CHECKPOINT_STEPS="$SAVE_CHECKPOINT_STEPS" \
        -e FULL_EVAL_TOP_K="$FULL_EVAL_TOP_K" \
        -e DEVICE="$DEVICE" \
        -e HELDOUT_QUORA_DEVICE="$HELDOUT_QUORA_DEVICE" \
        -e DOC_ACTIVE_K="$DOC_ACTIVE_K" \
        -e QUERY_ACTIVE_K="$QUERY_ACTIVE_K" \
        -e MAX_DF_RATIO="$MAX_DF_RATIO" \
        -e SAE_WEIGHT="$SAE_WEIGHT" \
        -e BM25_WEIGHT="$BM25_WEIGHT" \
        -e EVAL_DOC_BATCH_SIZE="$EVAL_DOC_BATCH_SIZE" \
        -e EVAL_QUERY_BATCH_SIZE="$EVAL_QUERY_BATCH_SIZE" \
        -e EVAL_SPARSE_SEARCH_BATCH_SIZE="$EVAL_SPARSE_SEARCH_BATCH_SIZE" \
        -e FULL_EVAL_BM25_RANKINGS_CACHE="$FULL_EVAL_BM25_RANKINGS_CACHE" \
        -e HELDOUT_BM25_RANKINGS_CACHE_ROOT="$HELDOUT_BM25_RANKINGS_CACHE_ROOT" \
        -e REUSE_EXTERNAL_EVALS="$REUSE_EXTERNAL_EVALS" \
        -e EVAL_D0="$EVAL_D0" \
        -v "$CONTAINER_HOME":/container-home \
        -v "$WORKSPACE":/workspace \
        -v "$DIFFSAE_DIR":/diffsae-codex \
        -v "$REMOTE_ROOT":"$REMOTE_ROOT" \
        -w /workspace \
        "$IMAGE" \
        bash -s <<'CONTAINER_SCRIPT'
set -euo pipefail

csv_to_words() {
    echo "$1" | tr ',' ' '
}

alpha_label() {
    echo "$1" | tr -d '.'
}

checkpoint_root() {
    local variant="$1"
    if [[ -s "$RUN_ROOT/$variant/bm25sae_stageb_best.pt" ]]; then
        echo "$RUN_ROOT"
        return
    fi
    case "$variant" in
        d1|d2|d3)
            echo "$STAGE_D_ROOT"
            ;;
        d4|d5|d6|d7|d8|d9|d10|d11|d12)
            if [[ -s "$STAGE_D1_SOURCE_ROOT/$variant/bm25sae_stageb_best.pt" ]]; then
                echo "$STAGE_D1_SOURCE_ROOT"
            else
                echo "$RUN_ROOT"
            fi
            ;;
        *)
            echo "$STAGE_D_ROOT"
            ;;
    esac
}

source_eval_root() {
    local variant="$1"
    if [[ "$REUSE_EXTERNAL_EVALS" != "1" ]]; then
        echo "$RUN_ROOT"
        return
    fi
    case "$variant" in
        d1|d2|d3)
            echo "$STAGE_D_ROOT"
            ;;
        d4|d5|d6|d7|d8|d9|d10|d11|d12)
            if [[ -d "$STAGE_D1_SOURCE_ROOT/${variant}_full_corpus_eval_top${FULL_EVAL_TOP_K}" ]]; then
                echo "$STAGE_D1_SOURCE_ROOT"
            else
                echo "$RUN_ROOT"
            fi
            ;;
        *)
            echo "$RUN_ROOT"
            ;;
    esac
}

eval_label_ready_at() {
    local root="$1"
    local label="$2"
    local eval_dir="$root/${label}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
    local followup="$root/${label}_followup/m160_followup_geometry_probe.json"
    local heldout_dir="$root/${label}_heldout_top1000"
    [[ \
        -s "$eval_dir/m110_full_corpus_index_eval.json" \
        && -s "$eval_dir/m110_full_corpus_rankings.jsonl" \
        && -s "$followup" \
        && -s "$heldout_dir/fiqa/m110_full_corpus_rankings.jsonl" \
        && -s "$heldout_dir/nfcorpus/m110_full_corpus_rankings.jsonl" \
        && -s "$heldout_dir/quora/m110_full_corpus_rankings.jsonl" \
    ]]
}

label_eval_root() {
    local label="$1"
    if eval_label_ready_at "$RUN_ROOT" "$label"; then
        echo "$RUN_ROOT"
        return
    fi
    if [[ "$REUSE_EXTERNAL_EVALS" != "1" ]]; then
        echo "$RUN_ROOT"
        return
    fi
    case "$label" in
        d0_d[1-8]_a*)
            if eval_label_ready_at "$STAGE_D1_INTERP_SOURCE_ROOT" "$label"; then
                echo "$STAGE_D1_INTERP_SOURCE_ROOT"
                return
            fi
            ;;
    esac
    echo "$RUN_ROOT"
}

variant_args() {
    case "$1" in
        d4)
            echo "--loss-sae-ce 1.0 --loss-boundary 0.5 --loss-recall 0.2 --loss-atom-margin 0.0 --loss-noharm 0.6 --loss-base-rank-distill-good 0.0 --compressible-1000-weight 0.3 --sampling-mode stage_d1"
            ;;
        d5)
            echo "--loss-sae-ce 1.0 --loss-boundary 0.5 --loss-recall 0.2 --loss-atom-margin 0.0 --loss-noharm 0.6 --loss-base-rank-distill-good 0.3 --compressible-1000-weight 0.3 --sampling-mode stage_d1"
            ;;
        d6)
            echo "--loss-sae-ce 0.2 --loss-boundary 0.75 --loss-recall 0.2 --loss-atom-margin 0.0 --loss-noharm 0.6 --loss-base-rank-distill-good 0.0 --compressible-1000-weight 0.3 --sampling-mode stage_d1"
            ;;
        d7)
            echo "--loss-sae-ce 0.0 --loss-boundary 1.0 --loss-recall 0.1 --loss-atom-margin 0.0 --loss-noharm 0.8 --loss-base-rank-distill-good 0.0 --compressible-1000-weight 0.3 --sampling-mode stage_d1"
            ;;
        d8)
            echo "--loss-sae-ce 1.0 --loss-boundary 0.5 --loss-recall 0.2 --loss-atom-margin 0.05 --loss-noharm 0.6 --loss-base-rank-distill-good 0.0 --compressible-1000-weight 0.3 --sampling-mode stage_d1"
            ;;
        d9)
            echo "--loss-sae-ce 0.30 --loss-boundary 0.80 --loss-recall 0.20 --loss-atom-margin 0.0 --loss-noharm 0.80 --loss-base-rank-distill-good 0.30 --compressible-1000-weight 0.0 --sampling-mode stage_d3 --boundary-negatives rank80_150 --noharm-negatives rank80_150 --base-rank-distill-negatives rank80_150 --noharm-row-mode fragile_already_good --base-rank-distill-row-mode fragile_already_good --base-rank-distill-margin 0.0 --fragile-auto-boundary-good --fragile-base-rank-min 80 --fragile-base-rank-max 100"
            ;;
        d10)
            echo "--loss-sae-ce 0.20 --loss-boundary 0.60 --loss-recall 0.15 --loss-atom-margin 0.0 --loss-noharm 1.00 --loss-base-rank-distill-good 0.40 --compressible-1000-weight 0.0 --sampling-mode stage_d3_safe --boundary-negatives rank80_150 --noharm-negatives rank80_150 --base-rank-distill-negatives rank80_150 --noharm-row-mode fragile_already_good --base-rank-distill-row-mode fragile_already_good --base-rank-distill-margin 0.0 --fragile-auto-boundary-good --fragile-base-rank-min 80 --fragile-base-rank-max 100"
            ;;
        d11)
            echo "--loss-sae-ce 0.20 --loss-boundary 1.00 --loss-recall 0.20 --loss-atom-margin 0.0 --loss-noharm 0.90 --loss-base-rank-distill-good 0.50 --compressible-1000-weight 0.0 --sampling-mode stage_d3 --boundary-negatives rank80_150 --noharm-negatives rank101_150 --base-rank-distill-negatives rank80_150 --noharm-row-mode fragile_already_good --base-rank-distill-row-mode fragile_already_good --boundary-margin 0.08 --noharm-margin 0.08 --base-rank-distill-margin 0.0 --fragile-auto-boundary-good --fragile-base-rank-min 80 --fragile-base-rank-max 100"
            ;;
        d12)
            echo "--loss-sae-ce 0.30 --loss-boundary 0.80 --loss-recall 0.20 --loss-atom-margin 0.0 --loss-noharm 0.30 --loss-base-rank-distill-good 0.0 --loss-pos-retention 0.50 --loss-intruder-no-increase 0.50 --compressible-1000-weight 0.0 --sampling-mode stage_d3 --boundary-negatives rank80_150 --noharm-negatives rank80_150 --intruder-no-increase-negatives rank80_150 --noharm-row-mode fragile_already_good --pos-retention-row-mode fragile_already_good --intruder-no-increase-row-mode fragile_already_good --boundary-margin 0.05 --noharm-margin 0.05 --pos-retention-margin 0.0 --intruder-no-increase-tolerance 0.02 --fragile-auto-boundary-good --fragile-base-rank-min 80 --fragile-base-rank-max 100"
            ;;
        *)
            echo "unknown variant $1" >&2
            return 1
            ;;
    esac
}

variant_init_checkpoint() {
    case "$1" in
        d10)
            echo "$D10_INIT_CHECKPOINT"
            ;;
        *)
            echo "$BASE_CHECKPOINT"
            ;;
    esac
}

variant_lr() {
    case "$1" in
        d10)
            echo "${D10_LR:-1.5e-5}"
            ;;
        d9|d11|d12)
            echo "${STAGE3_LR:-3.0e-5}"
            ;;
        *)
            echo "$LR"
            ;;
    esac
}

variant_steps() {
    case "$1" in
        d10)
            echo "${D10_STEPS:-1500}"
            ;;
        d9|d11|d12)
            echo "${STAGE3_STEPS:-3000}"
            ;;
        *)
            echo "$STEPS"
            ;;
    esac
}

variant_eval_every() {
    case "$1" in
        d9|d10|d11|d12)
            echo "${STAGE3_EVAL_EVERY:-500}"
            ;;
        *)
            echo "$EVAL_EVERY"
            ;;
    esac
}

variant_save_checkpoint_steps() {
    case "$1" in
        d10)
            echo "${D10_SAVE_CHECKPOINT_STEPS:-500,1000,1500}"
            ;;
        d9|d11|d12)
            echo "${STAGE3_SAVE_CHECKPOINT_STEPS:-500,1000,1500,3000}"
            ;;
        *)
            echo "$SAVE_CHECKPOINT_STEPS"
            ;;
    esac
}

eval_checkpoint() {
    local label="$1"
    local checkpoint="$2"
    local eval_dir="$RUN_ROOT/${label}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
    local followup_dir="$RUN_ROOT/${label}_followup"
    local heldout_dir="$RUN_ROOT/${label}_heldout_top1000"

    if [[ ! -s "$checkpoint" ]]; then
        echo "[stage-d1] missing checkpoint for $label: $checkpoint" >&2
        return 1
    fi

    if [[ -s "$eval_dir/m110_full_corpus_index_eval.json" && -s "$eval_dir/m110_full_corpus_rankings.jsonl" ]]; then
        echo "[stage-d1] reusing full eval $label at $eval_dir"
    else
        mkdir -p "$eval_dir"
        local bm25_source_args=(--bm25-cache "$EVAL_BM25_CACHE")
        if [[ -n "$FULL_EVAL_BM25_RANKINGS_CACHE" && -s "$FULL_EVAL_BM25_RANKINGS_CACHE" ]]; then
            bm25_source_args+=(--bm25-rankings-cache "$FULL_EVAL_BM25_RANKINGS_CACHE")
        fi
        python3 scripts/research_sae_m110_full_corpus_index_eval.py \
            --corpus-root "$EVAL_CORPUS" \
            --checkpoint "$checkpoint" \
            --output-dir "$eval_dir" \
            --top-k "$FULL_EVAL_TOP_K" \
            --write-rankings \
            --skip-dense \
            --drop-doc-texts-with-bm25-cache \
            "${bm25_source_args[@]}" \
            --score-fusion-sae-weight "$SAE_WEIGHT" \
            --score-fusion-bm25-weight "$BM25_WEIGHT" \
            --doc-active-k "$DOC_ACTIVE_K" \
            --query-active-k "$QUERY_ACTIVE_K" \
            --max-df-ratio "$MAX_DF_RATIO" \
            --sparse-search-batch-size "$EVAL_SPARSE_SEARCH_BATCH_SIZE" \
            --query-batch-size "$EVAL_QUERY_BATCH_SIZE" \
            --doc-batch-size "$EVAL_DOC_BATCH_SIZE" \
            --device "$DEVICE"
    fi

    if [[ -s "$followup_dir/m160_followup_geometry_probe.json" ]]; then
        echo "[stage-d1] reusing followup $label at $followup_dir"
    else
        mkdir -p "$followup_dir"
        python3 scripts/research_sae_m160_followup_geometry_probe.py \
            --corpus-root "$EVAL_CORPUS" \
            --checkpoint "$checkpoint" \
            --rankings "$eval_dir/m110_full_corpus_rankings.jsonl" \
            --output-dir "$followup_dir" \
            --checkpoint-name "stage-d1-$label" \
            --doc-active-k "$DOC_ACTIVE_K" \
            --query-active-k "$QUERY_ACTIVE_K" \
            --max-df-ratio "$MAX_DF_RATIO" \
            --top-k 1000 \
            --report-ks 20 100 200 500 1000 \
            --query-batch-size "$EVAL_QUERY_BATCH_SIZE" \
            --doc-batch-size "$EVAL_DOC_BATCH_SIZE" \
            --device "$DEVICE"
    fi

    for dataset in fiqa nfcorpus quora; do
        local corpus="$HELDOUT_CORPUS_ROOT/$dataset"
        local output_dir="$heldout_dir/$dataset"
        local dataset_device="$DEVICE"
        local sparse_backend="auto"
        local sparse_search_batch_size=256
        if [[ "$dataset" == "quora" ]]; then
            dataset_device="$HELDOUT_QUORA_DEVICE"
            sparse_backend="python"
            sparse_search_batch_size=1
        fi
        if [[ -s "$output_dir/m110_full_corpus_index_eval.json" && -s "$output_dir/m110_full_corpus_rankings.jsonl" ]]; then
            echo "[stage-d1] reusing heldout eval $label/$dataset at $output_dir"
            continue
        fi
        mkdir -p "$output_dir"
        local heldout_bm25_source_args=(--bm25-cache "$corpus/bm25_index_cache.pkl")
        local heldout_rankings_cache="$HELDOUT_BM25_RANKINGS_CACHE_ROOT/$dataset/m110_full_corpus_rankings.jsonl"
        if [[ -n "$HELDOUT_BM25_RANKINGS_CACHE_ROOT" && -s "$heldout_rankings_cache" ]]; then
            heldout_bm25_source_args+=(--bm25-rankings-cache "$heldout_rankings_cache")
        fi
        python3 scripts/research_sae_m110_full_corpus_index_eval.py \
            --corpus-root "$corpus" \
            --checkpoint "$checkpoint" \
            --output-dir "$output_dir" \
            --top-k 1000 \
            --write-rankings \
            --skip-dense \
            --drop-doc-texts-with-bm25-cache \
            "${heldout_bm25_source_args[@]}" \
            --score-fusion-sae-weight "$SAE_WEIGHT" \
            --score-fusion-bm25-weight "$BM25_WEIGHT" \
            --doc-active-k "$DOC_ACTIVE_K" \
            --query-active-k "$QUERY_ACTIVE_K" \
            --max-df-ratio "$MAX_DF_RATIO" \
            --sparse-index-backend "$sparse_backend" \
            --sparse-search-batch-size "$sparse_search_batch_size" \
            --query-batch-size "$EVAL_QUERY_BATCH_SIZE" \
            --doc-batch-size "$EVAL_DOC_BATCH_SIZE" \
            --device "$dataset_device"
    done
}

external_best_ready() {
    if [[ "$REUSE_EXTERNAL_EVALS" != "1" ]]; then
        return 1
    fi
    local variant="$1"
    local root
    root="$(source_eval_root "$variant")"
    local eval_dir="$root/${variant}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
    local followup="$root/${variant}_followup/m160_followup_geometry_probe.json"
    local heldout_dir="$root/${variant}_heldout_top1000"
    [[ \
        -s "$eval_dir/m110_full_corpus_index_eval.json" \
        && -s "$eval_dir/m110_full_corpus_rankings.jsonl" \
        && -s "$followup" \
        && -s "$heldout_dir/fiqa/m110_full_corpus_rankings.jsonl" \
        && -s "$heldout_dir/nfcorpus/m110_full_corpus_rankings.jsonl" \
        && -s "$heldout_dir/quora/m110_full_corpus_rankings.jsonl" \
    ]]
}

run_step_sweep() {
    for variant in $(csv_to_words "$SWEEP_VARIANTS"); do
        local root
        root="$(checkpoint_root "$variant")"
        for step in $(csv_to_words "$SWEEP_STEPS"); do
            local checkpoint="$root/$variant/bm25sae_stageb_step${step}.pt"
            if [[ -s "$checkpoint" ]]; then
                eval_checkpoint "${variant}_step${step}" "$checkpoint"
            else
                echo "[stage-d1] skip missing $variant step $step: $checkpoint"
            fi
        done
        local best="$root/$variant/bm25sae_stageb_best.pt"
        if [[ -s "$best" ]]; then
            if external_best_ready "$variant"; then
                echo "[stage-d1] reusing Stage-D best eval ${variant}_best from $(source_eval_root "$variant")"
            else
                eval_checkpoint "${variant}_best" "$best"
            fi
        else
            echo "[stage-d1] skip missing $variant best: $best"
        fi
    done
}

run_step_checkpoints_only() {
    for variant in $(csv_to_words "$SWEEP_VARIANTS"); do
        local root
        root="$(checkpoint_root "$variant")"
        for step in $(csv_to_words "$SWEEP_STEPS"); do
            local checkpoint="$root/$variant/bm25sae_stageb_step${step}.pt"
            if [[ -s "$checkpoint" ]]; then
                eval_checkpoint "${variant}_step${step}" "$checkpoint"
            else
                echo "[stage-d1] skip missing $variant step $step: $checkpoint"
            fi
        done
    done
}

run_interpolation() {
    for target in $(csv_to_words "$INTERP_TARGETS"); do
        local target_root
        target_root="$(checkpoint_root "$target")"
        local target_checkpoint="$target_root/$target/bm25sae_stageb_best.pt"
        if [[ ! -s "$target_checkpoint" ]]; then
            echo "[stage-d1] skip missing interpolation target $target_checkpoint"
            continue
        fi
        for alpha in $(csv_to_words "$INTERP_ALPHAS"); do
            local label="d0_${target}_a$(alpha_label "$alpha")"
            local out_dir="$RUN_ROOT/interpolations/$label"
            local checkpoint="$out_dir/bm25sae_stageb_best.pt"
            local source_checkpoint="$STAGE_D1_INTERP_SOURCE_ROOT/interpolations/$label/bm25sae_stageb_best.pt"
            if [[ "$REUSE_EXTERNAL_EVALS" == "1" ]] && eval_label_ready_at "$STAGE_D1_INTERP_SOURCE_ROOT" "$label"; then
                echo "[stage-d1] reusing interpolation eval $label from $STAGE_D1_INTERP_SOURCE_ROOT"
                continue
            elif [[ -s "$checkpoint" ]]; then
                echo "[stage-d1] reusing interpolation $label at $checkpoint"
            elif [[ -s "$source_checkpoint" ]]; then
                checkpoint="$source_checkpoint"
                echo "[stage-d1] reusing interpolation checkpoint $label at $checkpoint"
            else
                python3 scripts/research_sae_stage_d_interpolate.py \
                    --base-checkpoint "$BASE_CHECKPOINT" \
                    --target-checkpoint "$target_checkpoint" \
                    --output-checkpoint "$checkpoint" \
                    --alpha "$alpha" \
                    --run-name "ii42-m160a-stage-d1-${label}-v1"
            fi
            eval_checkpoint "$label" "$checkpoint"
        done
    done
}

run_d0_eval() {
    if [[ "$EVAL_D0" == "1" ]]; then
        eval_checkpoint "d0" "$BASE_CHECKPOINT"
    fi
}

run_train_variant() {
    local variant="$1"
    local output_dir="$RUN_ROOT/$variant"
    local args
    args="$(variant_args "$variant")"
    local init_checkpoint
    init_checkpoint="$(variant_init_checkpoint "$variant")"
    local train_steps
    train_steps="$(variant_steps "$variant")"
    local eval_every
    eval_every="$(variant_eval_every "$variant")"
    local checkpoint_steps
    checkpoint_steps="$(variant_save_checkpoint_steps "$variant")"
    local train_lr
    train_lr="$(variant_lr "$variant")"
    local fragile_args=()
    if [[ -n "$FRAGILE_QUERY_IDS" && -s "$FRAGILE_QUERY_IDS" ]]; then
        fragile_args+=(--fragile-query-ids "$FRAGILE_QUERY_IDS" --fragile-query-ids-mode both)
    fi
    if [[ -s "$output_dir/bm25sae_stageb_best.pt" ]]; then
        echo "[stage-d1] reusing trained $variant at $output_dir"
    else
        if [[ ! -s "$init_checkpoint" ]]; then
            echo "[stage-d1] missing init checkpoint for $variant: $init_checkpoint" >&2
            return 1
        fi
        mkdir -p "$output_dir"
        python3 scripts/research_sae_stage_d_train.py \
            --train-root "$C7_ROOT" \
            --eval-root "$C7_ROOT" \
            --output-dir "$output_dir" \
            --init-checkpoint "$init_checkpoint" \
            --run-name "ii42-m160a-stage-d1-${variant}-v1" \
            --candidate-k "$CANDIDATE_K" \
            --n-features 16384 \
            --feature-k 96 \
            --steps "$train_steps" \
            --st-after 1 \
            --batch-size "$BATCH_SIZE" \
            --eval-batch-size "$EVAL_BATCH_SIZE" \
            --eval-every "$eval_every" \
            --save-checkpoint-steps "$checkpoint_steps" \
            --lr "$train_lr" \
            --initial-sae-scale "$SAE_WEIGHT" \
            --initial-bm25-scale "$BM25_WEIGHT" \
            --device "$DEVICE" \
            "${fragile_args[@]}" \
            $args
    fi
    eval_checkpoint "$variant" "$output_dir/bm25sae_stageb_best.pt"
}

append_report_run() {
    local label="$1"
    local eval_dir="$RUN_ROOT/${label}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
    local followup="$RUN_ROOT/${label}_followup/m160_followup_geometry_probe.json"
    local heldout_dir="$RUN_ROOT/${label}_heldout_top1000"
    case "$label" in
        d0_d[1-8]_a*)
            local root
            root="$(label_eval_root "$label")"
            eval_dir="$root/${label}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
            followup="$root/${label}_followup/m160_followup_geometry_probe.json"
            heldout_dir="$root/${label}_heldout_top1000"
            ;;
        d[1-9]_best|d10_best|d11_best|d12_best)
            local variant="${label%_best}"
            local root
            root="$(source_eval_root "$variant")"
            if [[ "$root" == "$RUN_ROOT" ]]; then
                eval_dir="$root/${label}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
                followup="$root/${label}_followup/m160_followup_geometry_probe.json"
                heldout_dir="$root/${label}_heldout_top1000"
            else
                eval_dir="$root/${variant}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
                followup="$root/${variant}_followup/m160_followup_geometry_probe.json"
                heldout_dir="$root/${variant}_heldout_top1000"
            fi
            ;;
        d4|d5|d6|d7|d8|d9|d10|d11|d12)
            local root
            root="$(source_eval_root "$label")"
            if [[ "$root" != "$RUN_ROOT" ]]; then
                eval_dir="$root/${label}_full_corpus_eval_top${FULL_EVAL_TOP_K}"
                followup="$root/${label}_followup/m160_followup_geometry_probe.json"
                heldout_dir="$root/${label}_heldout_top1000"
            fi
            ;;
    esac
    local heldout_rankings="$heldout_dir/fiqa/m110_full_corpus_rankings.jsonl,$heldout_dir/nfcorpus/m110_full_corpus_rankings.jsonl,$heldout_dir/quora/m110_full_corpus_rankings.jsonl"
    if [[ \
        -s "$eval_dir/m110_full_corpus_index_eval.json" \
        && -s "$heldout_dir/fiqa/m110_full_corpus_rankings.jsonl" \
        && -s "$heldout_dir/nfcorpus/m110_full_corpus_rankings.jsonl" \
        && -s "$heldout_dir/quora/m110_full_corpus_rankings.jsonl" \
    ]]; then
        REPORT_ARGS+=(--run "$label=$eval_dir/m110_full_corpus_index_eval.json=$heldout_rankings=$followup")
    fi
}

run_report() {
    REPORT_ARGS=(
        --heldout-eval "$HELDOUT_EVAL"
        --output-dir "$REPORT_ROOT"
        --d0 "D0=$D0_EVAL_JSON=$D0_FOLLOWUP_JSON"
    )
    for variant in $(csv_to_words "$SWEEP_VARIANTS"); do
        for step in $(csv_to_words "$SWEEP_STEPS"); do
            append_report_run "${variant}_step${step}"
        done
        append_report_run "${variant}_best"
    done
    for target in $(csv_to_words "$INTERP_TARGETS"); do
        for alpha in $(csv_to_words "$INTERP_ALPHAS"); do
            append_report_run "d0_${target}_a$(alpha_label "$alpha")"
        done
    done
    for variant in d4 d5 d6 d7 d8 d9 d10 d11 d12; do
        append_report_run "$variant"
    done
    python3 scripts/research_sae_stage_d_report.py "${REPORT_ARGS[@]}"
}

run_stage3() {
    for variant in $(csv_to_words "${STAGE3_VARIANTS:-d9,d10,d11}"); do
        run_train_variant "$variant"
    done
    run_step_checkpoints_only
    if [[ "${STAGE3_RUN_INTERP:-0}" == "1" ]]; then
        run_interpolation
    fi
    run_report
}

case "$MODE" in
    stage2)
        run_d0_eval
        run_interpolation
        run_step_sweep
        run_report
        ;;
    lowcost)
        run_step_sweep
        run_interpolation
        run_report
        ;;
    sweep)
        run_step_sweep
        run_report
        ;;
    interp)
        run_interpolation
        run_report
        ;;
    d4|d5|d6|d7|d8)
        run_train_variant "$MODE"
        run_report
        ;;
    d9|d10|d11|d12)
        run_train_variant "$MODE"
        run_step_checkpoints_only
        run_report
        ;;
    stage3)
        run_stage3
        ;;
    report)
        run_d0_eval
        run_report
        ;;
    *)
        echo "unsupported MODE=$MODE" >&2
        exit 1
        ;;
esac
CONTAINER_SCRIPT
}

run_in_container 2>&1 | tee "$LOG"
