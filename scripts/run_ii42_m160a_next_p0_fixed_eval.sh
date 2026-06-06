#!/usr/bin/env bash

set -euo pipefail

WORKSPACE="${WORKSPACE:-/home/huoju/Work/II-42-dev}"
RUNTIME_ROOT="${RUNTIME_ROOT:-/home/huoju/leask}"
RUNS_ROOT="${RUNS_ROOT:-$RUNTIME_ROOT/runs}"
LOG_ROOT="${LOG_ROOT:-$RUNTIME_ROOT/logs}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$RUNTIME_ROOT/diffsae-codex}"

EVAL_CORPUS="${EVAL_CORPUS:-$RUNS_ROOT/m130-pplx-all-data-eval-corpus}"
EVAL_BM25_CACHE="${EVAL_BM25_CACHE:-$EVAL_CORPUS/bm25_index_cache.pkl}"
BM25_RANKINGS_CACHE="${BM25_RANKINGS_CACHE:-$RUNS_ROOT/bm25sae-m160a-latest-stageb-direct-v1-full-corpus-eval-doc64-q80/m110_full_corpus_rankings.jsonl}"

FIXED_EVAL_ROOT="${FIXED_EVAL_ROOT:-$RUNS_ROOT/ii42-m160a-next-fixed-eval-v1}"
GEOMETRY_ROOT="${GEOMETRY_ROOT:-$RUNS_ROOT/ii42-m160a-next-geometry-v1}"

REPEATS="${REPEATS:-3}"
ONLY="${ONLY:-}"
FORCE="${FORCE:-0}"
RUN_FOLLOWUP="${RUN_FOLLOWUP:-1}"
RUN_DENSE_DEPTH="${RUN_DENSE_DEPTH:-1}"
DEVICE="${DEVICE:-cuda}"

DOC_ACTIVE_K="${DOC_ACTIVE_K:-96}"
QUERY_ACTIVE_K="${QUERY_ACTIVE_K:-96}"
MAX_DF_RATIO="${MAX_DF_RATIO:-0.12}"
TOP_K="${TOP_K:-100}"
SAE_WEIGHT="${SAE_WEIGHT:-1.0}"
BM25_WEIGHT="${BM25_WEIGHT:-0.45}"

declare -A CHECKPOINTS=(
    [simple_c6]="$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-loss-v1/bm25sae_stageb_best.pt"
    [b2-recall020]="$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-v1/bm25sae_stageb_best.pt"
    [b2-recall020-broad-step12000]="$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt"
    [b2-finalhard005]="$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-ablate-b2-finalhard005-v1/bm25sae_stageb_best.pt"
    [b2-saehard010]="$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-ablate-b2-saehard010-v1/bm25sae_stageb_best.pt"
    [b2-recall050-teacherkl005]="$RUNS_ROOT/ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall050-teacherkl005-v1/bm25sae_stageb_best.pt"
)

DETERMINISTIC_ORDER=(
    simple_c6
    b2-recall020
    b2-recall020-broad-step12000
)

CONTROL_ORDER=(
    b2-finalhard005
    b2-saehard010
    b2-recall050-teacherkl005
)

selected() {
    local name="$1"
    [[ -z "$ONLY" || ",$ONLY," == *",$name,"* ]]
}

run_eval() {
    local name="$1"
    local rep="$2"
    local checkpoint="$3"
    local rep_dir
    rep_dir="$(printf 'rep%02d' "$rep")"
    local output_dir="$FIXED_EVAL_ROOT/$name/$rep_dir"
    local eval_json="$output_dir/m110_full_corpus_index_eval.json"
    local rankings="$output_dir/m110_full_corpus_rankings.jsonl"

    if [[ "$FORCE" != "1" && -s "$eval_json" && -s "$rankings" ]]; then
        echo "[p0] skip existing eval $name/$rep_dir"
        return
    fi

    mkdir -p "$output_dir"
    echo "[p0] eval $name/$rep_dir checkpoint=$checkpoint"
    python3 scripts/research_sae_m110_full_corpus_index_eval.py \
        --corpus-root "$EVAL_CORPUS" \
        --checkpoint "$checkpoint" \
        --output-dir "$output_dir" \
        --write-rankings \
        --bm25-cache "$EVAL_BM25_CACHE" \
        --bm25-rankings-cache "$BM25_RANKINGS_CACHE" \
        --score-fusion-sae-weight "$SAE_WEIGHT" \
        --score-fusion-bm25-weight "$BM25_WEIGHT" \
        --doc-active-k "$DOC_ACTIVE_K" \
        --query-active-k "$QUERY_ACTIVE_K" \
        --max-df-ratio "$MAX_DF_RATIO" \
        --top-k "$TOP_K" \
        --query-batch-size 64 \
        --doc-batch-size 2048 \
        --device "$DEVICE"

    python3 scripts/research_sae_m130_miss_taxonomy.py \
        --rankings "$rankings" \
        --output "$output_dir/bm25sae_miss_taxonomy.json"
}

run_followup() {
    local name="$1"
    local checkpoint="$2"
    local rankings="$FIXED_EVAL_ROOT/$name/rep01/m110_full_corpus_rankings.jsonl"
    local output_dir="$GEOMETRY_ROOT/followup/$name"
    local probe_json="$output_dir/m160_followup_geometry_probe.json"

    if [[ "$RUN_FOLLOWUP" != "1" ]]; then
        return
    fi
    if [[ "$FORCE" != "1" && -s "$probe_json" ]]; then
        echo "[p0] skip existing followup $name"
        return
    fi
    mkdir -p "$output_dir"
    echo "[p0] followup $name"
    python3 scripts/research_sae_m160_followup_geometry_probe.py \
        --corpus-root "$EVAL_CORPUS" \
        --checkpoint "$checkpoint" \
        --rankings "$rankings" \
        --output-dir "$output_dir" \
        --checkpoint-name "$name" \
        --doc-active-k "$DOC_ACTIVE_K" \
        --query-active-k "$QUERY_ACTIVE_K" \
        --max-df-ratio "$MAX_DF_RATIO" \
        --top-k 1000 \
        --report-ks 20 100 200 500 1000 \
        --query-batch-size 64 \
        --doc-batch-size 2048 \
        --device "$DEVICE"
}

run_dense_depth() {
    local output_dir="$FIXED_EVAL_ROOT/dense-depth-top1000"
    local eval_json="$output_dir/m110_full_corpus_index_eval.json"
    if [[ "$RUN_DENSE_DEPTH" != "1" ]]; then
        return
    fi
    if [[ "$FORCE" != "1" && -s "$eval_json" ]]; then
        echo "[p0] skip existing dense depth control"
        return
    fi
    mkdir -p "$output_dir"
    echo "[p0] dense depth top1000 control"
    python3 scripts/research_sae_m110_full_corpus_index_eval.py \
        --corpus-root "$EVAL_CORPUS" \
        --checkpoint "${CHECKPOINTS[simple_c6]}" \
        --output-dir "$output_dir" \
        --write-rankings \
        --skip-sae \
        --bm25-cache "$EVAL_BM25_CACHE" \
        --bm25-rankings-cache "$BM25_RANKINGS_CACHE" \
        --score-fusion-dense-weight 1.0 \
        --score-fusion-bm25-weight "$BM25_WEIGHT" \
        --top-k 1000 \
        --query-batch-size 64 \
        --doc-batch-size 2048 \
        --device "$DEVICE"
}

write_reports() {
    local report_args=(
        --eval-root "$FIXED_EVAL_ROOT"
        --geometry-root "$GEOMETRY_ROOT"
    )
    if [[ -s "$FIXED_EVAL_ROOT/dense-depth-top1000/m110_full_corpus_rankings.jsonl" ]]; then
        report_args+=(
            --dense-depth-rankings "$FIXED_EVAL_ROOT/dense-depth-top1000/m110_full_corpus_rankings.jsonl"
        )
    fi
    python3 scripts/research_sae_m160_p0_report.py "${report_args[@]}"

    python3 scripts/research_sae_m160_ablation_matrix.py \
        --eval-root "$FIXED_EVAL_ROOT" \
        --output-dir "$FIXED_EVAL_ROOT/_p0_report" \
        --checkpoint "simple_c6=$FIXED_EVAL_ROOT/simple_c6/rep01" \
        --checkpoint "b2-recall020=$FIXED_EVAL_ROOT/b2-recall020/rep01" \
        --checkpoint "b2-recall020-broad-step12000=$FIXED_EVAL_ROOT/b2-recall020-broad-step12000/rep01" \
        --checkpoint "b2-finalhard005=$FIXED_EVAL_ROOT/b2-finalhard005/rep01" \
        --checkpoint "b2-saehard010=$FIXED_EVAL_ROOT/b2-saehard010/rep01" \
        --checkpoint "b2-recall050-teacherkl005=$FIXED_EVAL_ROOT/b2-recall050-teacherkl005/rep01"
}

main() {
    cd "$WORKSPACE"
    mkdir -p "$FIXED_EVAL_ROOT" "$GEOMETRY_ROOT" "$LOG_ROOT"
    export PYTHONPATH="$WORKSPACE/scripts:$DIFFSAE_DIR/src:${PYTHONPATH:-}"

    for name in "${DETERMINISTIC_ORDER[@]}"; do
        selected "$name" || continue
        for rep in $(seq 1 "$REPEATS"); do
            run_eval "$name" "$rep" "${CHECKPOINTS[$name]}"
        done
        run_followup "$name" "${CHECKPOINTS[$name]}"
    done

    for name in "${CONTROL_ORDER[@]}"; do
        selected "$name" || continue
        run_eval "$name" 1 "${CHECKPOINTS[$name]}"
        run_followup "$name" "${CHECKPOINTS[$name]}"
    done

    run_dense_depth
    write_reports
    echo "[p0] done"
}

main "$@"
