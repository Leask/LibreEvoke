#!/usr/bin/env bash
set -euo pipefail

# Batch P1/M549U product-atom generation.
#
# This is a data preparation runner only.  It calls the single-file M549U
# encoder runner with EMIT_PRODUCT_ATOMS=1 and writes JSONL files consumed by
# load_p1_atom_jsonl_to_pg.py / ii42_model_generation_upsert_from_table.

export PYTHONPATH="${PYTHONPATH:-scripts}"

DEFAULT_COMPILER_CHECKPOINT="/home/huoju/leask/runs"
DEFAULT_COMPILER_CHECKPOINT+="/ii42-m549u-unified-output-compiler-v1"
DEFAULT_COMPILER_CHECKPOINT+="/m549u_active_locked_numpy_broad10_seed5532"
DEFAULT_COMPILER_CHECKPOINT+="/m549u_active_locked_numpy_broad10_seed5532.compiler.pt"

export SOURCE_ROOT="${SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
export ATOM_ROOT="${ATOM_ROOT:-/home/huoju/leask/runs/ii42-m603-p1-product-atoms-v1}"
export DATASETS="${DATASETS:-}"
export COMPILER_CHECKPOINT="${COMPILER_CHECKPOINT:-$DEFAULT_COMPILER_CHECKPOINT}"
export COMPILER_NAME="${COMPILER_NAME:-m549u_active_locked}"
export COMPILER_DEVICE="${COMPILER_DEVICE:-cuda}"
export DEVICE="${DEVICE:-cuda}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-0}"
export MAX_TEXT_CHARS="${MAX_TEXT_CHARS:-6000}"
export PRODUCT_ATOM_ACTIVE_DIMS="${PRODUCT_ATOM_ACTIVE_DIMS:-128}"
export SEMANTIC_ATOM_SCALE="${SEMANTIC_ATOM_SCALE:-1.0}"
export SEMANTIC_ATOM_SOURCE="${SEMANTIC_ATOM_SOURCE:-1}"
export PROGRESS_EVERY="${PROGRESS_EVERY:-1000}"
export RUN_DOCUMENTS="${RUN_DOCUMENTS:-1}"
export RUN_QUERIES="${RUN_QUERIES:-1}"
export SKIP_EXISTING="${SKIP_EXISTING:-1}"
export RESUME="${RESUME:-1}"
export LINE_START="${LINE_START:-1}"
export LINE_END="${LINE_END:-0}"
export DOCUMENT_LINE_START="${DOCUMENT_LINE_START:-$LINE_START}"
export DOCUMENT_LINE_END="${DOCUMENT_LINE_END:-$LINE_END}"
export QUERY_LINE_START="${QUERY_LINE_START:-$LINE_START}"
export QUERY_LINE_END="${QUERY_LINE_END:-$LINE_END}"
export SHARD_LABEL="${SHARD_LABEL:-}"

if [[ ! -f "$COMPILER_CHECKPOINT" ]]; then
    echo "COMPILER_CHECKPOINT does not exist: $COMPILER_CHECKPOINT" >&2
    exit 2
fi

if [[ ! -d "$SOURCE_ROOT" ]]; then
    echo "SOURCE_ROOT does not exist: $SOURCE_ROOT" >&2
    exit 2
fi

if [[ -z "$DATASETS" ]]; then
    DATASETS="$(
        find "$SOURCE_ROOT" -mindepth 1 -maxdepth 1 -type d \
            -exec basename {} \; | sort | paste -sd, -
    )"
fi

if [[ -z "$DATASETS" ]]; then
    echo "No datasets selected" >&2
    exit 2
fi

mkdir -p "$ATOM_ROOT/logs"

run_one() {
    local dataset="$1"
    local split="$2"
    local input="$SOURCE_ROOT/$dataset/$split.jsonl"
    local output_name
    local output
    local log_path
    local input_lines
    local output_lines
    local line_start
    local line_end
    local upper_line
    local expected_lines
    local log_suffix

    if [[ "$split" == "documents" ]]; then
        line_start="$DOCUMENT_LINE_START"
        line_end="$DOCUMENT_LINE_END"
    else
        line_start="$QUERY_LINE_START"
        line_end="$QUERY_LINE_END"
    fi
    if [[ -n "$SHARD_LABEL" ]]; then
        output_name="${split}.p1_atoms.${SHARD_LABEL}.jsonl"
        log_suffix="${split}_${SHARD_LABEL}"
    elif [[ "$split" == "documents" ]]; then
        output_name="documents.p1_atoms.jsonl"
        log_suffix="$split"
    else
        output_name="queries.p1_atoms.jsonl"
        log_suffix="$split"
    fi
    output="$ATOM_ROOT/$dataset/$output_name"
    log_path="$ATOM_ROOT/logs/${dataset}_${log_suffix}.log"

    if [[ ! -f "$input" ]]; then
        echo "[m603-p1-atoms] missing $input; skip" | tee -a "$log_path"
        return 0
    fi
    input_lines="$(wc -l < "$input" | tr -d '[:space:]')"
    if [[ "$line_end" != "0" && "$line_end" -lt "$input_lines" ]]; then
        upper_line="$line_end"
    else
        upper_line="$input_lines"
    fi
    if [[ "$line_start" -gt "$upper_line" ]]; then
        expected_lines=0
    else
        expected_lines=$((upper_line - line_start + 1))
    fi
    if [[ "$expected_lines" -eq 0 ]]; then
        echo "[m603-p1-atoms] empty shard $dataset $split; skip" \
            | tee -a "$log_path"
        return 0
    fi
    if [[ "$SKIP_EXISTING" == "1" && -s "$output" ]]; then
        output_lines="$(wc -l < "$output" | tr -d '[:space:]')"
        if [[ "$output_lines" -ge "$expected_lines" ]]; then
            echo "[m603-p1-atoms] complete $output; skip" | tee -a "$log_path"
            return 0
        fi
        echo "[m603-p1-atoms] partial $output ($output_lines/$expected_lines); resume" \
            | tee -a "$log_path"
    fi

    mkdir -p "$(dirname "$output")"
    echo "[m603-p1-atoms] $dataset $split $line_start-$line_end -> $output" \
        | tee "$log_path"
    env \
        INPUT="$input" \
        OUTPUT="$output" \
        DEVICE="$DEVICE" \
        BATCH_SIZE="$BATCH_SIZE" \
        MAX_SEQ_LENGTH="$MAX_SEQ_LENGTH" \
        MAX_TEXT_CHARS="$MAX_TEXT_CHARS" \
        COMPILER_CHECKPOINT="$COMPILER_CHECKPOINT" \
        COMPILER_NAME="$COMPILER_NAME" \
        COMPILER_DEVICE="$COMPILER_DEVICE" \
        EMIT_PRODUCT_ATOMS=1 \
        PRODUCT_ATOM_ACTIVE_DIMS="$PRODUCT_ATOM_ACTIVE_DIMS" \
        SEMANTIC_ATOM_SCALE="$SEMANTIC_ATOM_SCALE" \
        SEMANTIC_ATOM_SOURCE="$SEMANTIC_ATOM_SOURCE" \
        SPARSE_ACTIVE_DIMS=0 \
        INCLUDE_ROOT=0 \
        RESUME="$RESUME" \
        LINE_START="$line_start" \
        LINE_END="$line_end" \
        PROGRESS_EVERY="$PROGRESS_EVERY" \
        bash scripts/run_m549u_encode_jsonl_spark.sh 2>&1 | tee -a "$log_path"
}

IFS=',' read -r -a dataset_list <<< "$DATASETS"
for dataset in "${dataset_list[@]}"; do
    dataset="${dataset//[[:space:]]/}"
    if [[ -z "$dataset" ]]; then
        continue
    fi
    if [[ "$RUN_DOCUMENTS" == "1" ]]; then
        run_one "$dataset" documents
    fi
    if [[ "$RUN_QUERIES" == "1" ]]; then
        run_one "$dataset" queries
    fi
done

echo "[m603-p1-atoms] done: $ATOM_ROOT"
