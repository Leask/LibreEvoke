#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${RUN_DIR:-/home/huoju/leask/runs/ii42-m1520-ursi-v1}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
PYTHON="${PYTHON:-/home/huoju/leask/runs/ii42-m1513-ssr-grouped-canary-v1/venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/data/psql_bm25s_sae_beir15_shared}"
CODEBOOK="${CODEBOOK:-${RUN_DIR}/m1520c/codebook-32k.pt}"
DATASETS="${DATASETS:-nfcorpus scifact fiqa}"
LOG="${LOG:-${RUN_DIR}/m1520c/encode.log}"
EXIT_STATUS="${EXIT_STATUS:-${RUN_DIR}/m1520c/encode.exit}"

if [[ ! -f "${CODEBOOK}" ]]; then
    echo "Missing codebook: ${CODEBOOK}" >&2
    exit 2
fi
if [[ -e "${LOG}" || -e "${EXIT_STATUS}" ]]; then
    echo 'Refusing to overwrite an existing M1520C encode log.' >&2
    exit 2
fi

read -r -a dataset_array <<< "${DATASETS}"
for dataset in "${dataset_array[@]}"; do
    output_dir="${RUN_DIR}/m1520c/${dataset}"
    if [[ -e "${output_dir}/documents.jsonl" || \
          -e "${output_dir}/queries.jsonl" ]]; then
        echo "Refusing to overwrite encoded ${dataset} artifacts." >&2
        exit 2
    fi
    mkdir -p "${output_dir}"
done

encode_rows() {
    local dataset="$1"
    local kind="$2"
    local top_k="$3"
    local max_length="$4"
    local input_name
    local output_name
    local -a df_args=()
    if [[ "${kind}" == 'document' ]]; then
        input_name='documents.jsonl'
        output_name='documents.jsonl'
    else
        input_name='queries.jsonl'
        output_name='queries.jsonl'
        df_args=(
            --df-from-documents
            "${RUN_DIR}/m1520c/${dataset}/documents.jsonl"
        )
    fi
    docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        -v /home/huoju/leask:/home/huoju/leask \
        -e HF_HOME=/home/huoju/leask/hf_cache \
        "${IMAGE}" \
        "${PYTHON}" \
        "${RUN_DIR}/src/build_m1520_ursi_codebook.py" encode \
        --model-path "${MODEL_PATH}" \
        --codebook "${CODEBOOK}" \
        --input "${DATA_ROOT}/${dataset}/${input_name}" \
        --output "${RUN_DIR}/m1520c/${dataset}/${output_name}" \
        --kind "${kind}" \
        --device cuda \
        --max-length "${max_length}" \
        --batch-size "${BATCH_SIZE:-32}" \
        --top-k "${top_k}" \
        "${df_args[@]}"
}

set +e
(
    set -e
    for dataset in "${dataset_array[@]}"; do
        encode_rows "${dataset}" document 96 256
        encode_rows "${dataset}" query 24 128
    done
) 2>&1 | tee "${LOG}"
status="${PIPESTATUS[0]}"
set -e
printf '%s\n' "${status}" > "${EXIT_STATUS}"
exit "${status}"
