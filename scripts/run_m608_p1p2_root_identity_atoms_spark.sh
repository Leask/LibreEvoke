#!/usr/bin/env bash
set -euo pipefail

# Batch P1.2 dense-root product-atom generation.
#
# This runner compiles precomputed dense-root JSONL rows into signed-coordinate
# product atoms without the M549U compiler.  It is the native-index bridge for
# the M607/M608 active512 dense-equivalent surface: documents and queries are
# emitted as documents.p1_atoms.jsonl / queries.p1_atoms.jsonl so the existing
# M603 native DB/plugin matrix runner can be reused unchanged.

export PYTHONPATH="${PYTHONPATH:-scripts}"

export SOURCE_ROOT="${SOURCE_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
export ATOM_ROOT="${ATOM_ROOT:-/home/huoju/leask/runs/ii42-m608-p1p2-root-identity-atoms-v1}"
export DATASETS="${DATASETS:-}"
export SUPPORT_MODE="${SUPPORT_MODE:-root_identity}"
export COMPILER_CHECKPOINT="${COMPILER_CHECKPOINT:-}"
export DOCUMENT_COMPILER_CHECKPOINT="${DOCUMENT_COMPILER_CHECKPOINT:-$COMPILER_CHECKPOINT}"
export QUERY_COMPILER_CHECKPOINT="${QUERY_COMPILER_CHECKPOINT:-$COMPILER_CHECKPOINT}"
export COMPILER_DEVICE="${COMPILER_DEVICE:-cpu}"
export DOCUMENT_COMPILER_PROJECTION_SIDE="${DOCUMENT_COMPILER_PROJECTION_SIDE:-doc}"
export QUERY_COMPILER_PROJECTION_SIDE="${QUERY_COMPILER_PROJECTION_SIDE:-query}"
export COMPILER_NAME="${COMPILER_NAME:-p1p2_dense_root_identity}"
export BATCH_SIZE="${BATCH_SIZE:-2048}"
export MAX_TEXT_CHARS="${MAX_TEXT_CHARS:-6000}"
export PRODUCT_ATOM_ACTIVE_DIMS="${PRODUCT_ATOM_ACTIVE_DIMS:-512}"
export ATOM_NAMESPACE="${ATOM_NAMESPACE:-p1p2_dense_root_signed_coordinate_v1}"
export SEMANTIC_ATOM_SCALE="${SEMANTIC_ATOM_SCALE:-1.0}"
export SEMANTIC_ATOM_SOURCE="${SEMANTIC_ATOM_SOURCE:-1}"
export SEMANTIC_SOURCE_NAME="${SEMANTIC_SOURCE_NAME:-p1p2_dense_root_identity}"
export DOCUMENT_ATOM_EMISSION_MODE="${DOCUMENT_ATOM_EMISSION_MODE:-matched_sign_positive}"
export QUERY_ATOM_EMISSION_MODE="${QUERY_ATOM_EMISSION_MODE:-matched_sign_positive}"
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

if [[ "$SUPPORT_MODE" != "root_identity" && "$SUPPORT_MODE" != "trained_checkpoint" ]]; then
    echo "SUPPORT_MODE must be root_identity or trained_checkpoint" >&2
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
    local atom_emission_mode
    local compiler_checkpoint
    local compiler_projection_side
    local compiler_args=()
    local upper_line
    local expected_lines
    local log_suffix
    local resume_flag=()

    if [[ "$split" == "documents" ]]; then
        line_start="$DOCUMENT_LINE_START"
        line_end="$DOCUMENT_LINE_END"
        atom_emission_mode="$DOCUMENT_ATOM_EMISSION_MODE"
        compiler_checkpoint="$DOCUMENT_COMPILER_CHECKPOINT"
        compiler_projection_side="$DOCUMENT_COMPILER_PROJECTION_SIDE"
    else
        line_start="$QUERY_LINE_START"
        line_end="$QUERY_LINE_END"
        atom_emission_mode="$QUERY_ATOM_EMISSION_MODE"
        compiler_checkpoint="$QUERY_COMPILER_CHECKPOINT"
        compiler_projection_side="$QUERY_COMPILER_PROJECTION_SIDE"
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
        echo "[m608-p1p2-atoms] missing $input; skip" | tee -a "$log_path"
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
        echo "[m608-p1p2-atoms] empty shard $dataset $split; skip" \
            | tee -a "$log_path"
        return 0
    fi
    if [[ "$SKIP_EXISTING" == "1" && -s "$output" ]]; then
        output_lines="$(wc -l < "$output" | tr -d '[:space:]')"
        if [[ "$output_lines" -ge "$expected_lines" ]]; then
            echo "[m608-p1p2-atoms] complete $output; skip" \
                | tee -a "$log_path"
            return 0
        fi
        echo "[m608-p1p2-atoms] partial $output ($output_lines/$expected_lines); resume" \
            | tee -a "$log_path"
    fi

    if [[ "$RESUME" == "1" ]]; then
        resume_flag=(--resume)
    fi
    if [[ -n "$compiler_checkpoint" ]]; then
        compiler_args=(
            --compiler-checkpoint "$compiler_checkpoint"
            --compiler-device "$COMPILER_DEVICE"
            --compiler-projection-side "$compiler_projection_side"
        )
    fi

    mkdir -p "$(dirname "$output")"
    echo "[m608-p1p2-atoms] $dataset $split $line_start-$line_end -> $output" \
        | tee "$log_path"
    python3 scripts/compile_m603_p1_atoms_from_root_jsonl.py \
        --input "$input" \
        --output "$output" \
        --support-mode "$SUPPORT_MODE" \
        "${compiler_args[@]}" \
        --compiler-name "$COMPILER_NAME" \
        --batch-size "$BATCH_SIZE" \
        --line-start "$line_start" \
        --line-end "$line_end" \
        --product-atom-active-dims "$PRODUCT_ATOM_ACTIVE_DIMS" \
        --atom-emission-mode "$atom_emission_mode" \
        --atom-namespace "$ATOM_NAMESPACE" \
        --semantic-atom-scale "$SEMANTIC_ATOM_SCALE" \
        --semantic-atom-source "$SEMANTIC_ATOM_SOURCE" \
        --semantic-source-name "$SEMANTIC_SOURCE_NAME" \
        --max-text-chars "$MAX_TEXT_CHARS" \
        --progress-every "$PROGRESS_EVERY" \
        "${resume_flag[@]}" 2>&1 | tee -a "$log_path"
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

echo "[m608-p1p2-atoms] done: $ATOM_ROOT"
