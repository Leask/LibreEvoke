#!/usr/bin/env bash
set -euo pipefail

M1900_ROOT="${M1900_ROOT:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
M1910_ROOT="${M1910_ROOT:-/home/huoju/leask/runs/ii42-m1910-latent-terms-native-bmp-v1}"
M1914_ROOT="${M1914_ROOT:-/home/huoju/leask/runs/ii42-m1914-granite-fixed-support-v1}"
SOURCE_DIR="${SOURCE_DIR:-${M1900_ROOT}/source}"
MODEL_REVISION="${MODEL_REVISION:-ad82b1fd09541c998c8d45045d601c51fdb8a9b7}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--ibm-granite--granite-embedding-30m-sparse/snapshots/${MODEL_REVISION}}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
CALIBRATION_ROOT="${CALIBRATION_ROOT:-${M1914_ROOT}/calibration}"
SURFACE_ROOT="${SURFACE_ROOT:-${M1914_ROOT}/transfer-surfaces}"
NATIVE_ROOT="${NATIVE_ROOT:-${M1914_ROOT}/transfer-native}"
SUMMARY_ROOT="${SUMMARY_ROOT:-${M1914_ROOT}/transfer-summary}"
LOG_DIR="${LOG_DIR:-${M1914_ROOT}/logs}"
LOCK_DIR="${LOCK_DIR:-${M1914_ROOT}/locks}"
INDEX_ROOT="${INDEX_ROOT:-${M1914_ROOT}/transfer-indexes}"
PY_IMAGE="${PY_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUST_IMAGE="${RUST_IMAGE:-rust:1.88-bookworm}"
PYTHON="${PYTHON:-${M1900_ROOT}/venv/bin/python}"
BMP_PYTHON="${BMP_PYTHON:-${M1910_ROOT}/bmp/venv/bin/python}"
BMP_SCRIPT="${BMP_SCRIPT:-${M1910_ROOT}/bmp/source/scripts/benchmark_m1660_official_bmp.py}"
BMP_PATCH="${BMP_PATCH:-${M1910_ROOT}/bmp/source/patches/bmp-0.2-exact-topk.patch}"
DATASETS=(arguana nfcorpus scifact)
MODES=(parent calibrated)

required=(
    "${SOURCE_DIR}/scripts/prepare_m1914_granite_transfer_surfaces.py"
    "${SOURCE_DIR}/scripts/summarize_m1914_granite_transfer_native.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
    "${CALIBRATION_ROOT}/summary.json"
    "${CALIBRATION_ROOT}/selected_calibrator.npz"
    "${BMP_SCRIPT}"
    "${BMP_PATCH}"
)
for dataset in "${DATASETS[@]}"; do
    required+=(
        "${DATA_ROOT}/${dataset}/documents.input.jsonl"
        "${DATA_ROOT}/${dataset}/queries.input.jsonl"
        "${DATA_ROOT}/${dataset}/quality_qrels.json"
    )
done
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1914 transfer input: %s\n' "${path}" >&2
        exit 66
    fi
done

mkdir -p "${LOG_DIR}" "${LOCK_DIR}" "${INDEX_ROOT}"
exec 9>"${LOCK_DIR}/m1914-transfer.lock"
if ! flock -n 9; then
    printf 'another M1914 transfer runner owns the experiment lock\n' >&2
    exit 75
fi

if [[ ! -s "${SURFACE_ROOT}/summary.json" ]]; then
    if [[ -e "${SURFACE_ROOT}" ]]; then
        printf 'incomplete M1914 transfer surface: %s\n' "${SURFACE_ROOT}" >&2
        exit 73
    fi
    docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${SOURCE_DIR}" \
        "${PY_IMAGE}" \
        "${PYTHON}" \
        scripts/prepare_m1914_granite_transfer_surfaces.py \
        --model-path "${MODEL_PATH}" \
        --data-root "${DATA_ROOT}" \
        --calibration-root "${CALIBRATION_ROOT}" \
        --output-root "${SURFACE_ROOT}" \
        2>&1 | tee "${LOG_DIR}/transfer-surfaces.log"
fi

for dataset in "${DATASETS[@]}"; do
    for mode in "${MODES[@]}"; do
        surface="${SURFACE_ROOT}/${dataset}/${mode}"
        output="${NATIVE_ROOT}/${dataset}/${mode}"
        index="${INDEX_ROOT}/${dataset}-${mode}-b16-u32.bmp"
        if [[ -s "${output}/summary.json" ]]; then
            continue
        fi
        if [[ -e "${output}" ]]; then
            printf 'incomplete M1914 transfer native output: %s\n' "${output}" >&2
            exit 73
        fi
        docker run --rm \
            -v /home/huoju/leask:/home/huoju/leask \
            -w "${M1910_ROOT}/bmp/source/scripts" \
            "${RUST_IMAGE}" \
            "${BMP_PYTHON}" \
            "${BMP_SCRIPT}" \
            --documents "${surface}/${dataset}.documents.npz" \
            --queries "${surface}/${dataset}.queries.npz" \
            --document-ids "${surface}/${dataset}.document_ids.txt" \
            --query-ids "${surface}/${dataset}.query_ids.txt" \
            --qrels "${surface}/${dataset}.quality_qrels.json" \
            --float-reference "${surface}/float_reference.json" \
            --dataset "${dataset}" \
            --engine-patch "${BMP_PATCH}" \
            --index "${index}" \
            --output-dir "${output}" \
            2>&1 | tee "${LOG_DIR}/transfer-${dataset}-${mode}.log"
    done
done

if [[ -e "${SUMMARY_ROOT}" ]]; then
    printf 'refusing to overwrite M1914 transfer summary: %s\n' "${SUMMARY_ROOT}" >&2
    exit 73
fi
docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${SOURCE_DIR}" \
    "${PY_IMAGE}" \
    "${PYTHON}" \
    scripts/summarize_m1914_granite_transfer_native.py \
    --surface-root "${SURFACE_ROOT}" \
    --native-root "${NATIVE_ROOT}" \
    --output-dir "${SUMMARY_ROOT}" \
    2>&1 | tee "${LOG_DIR}/transfer-summary.log"

test -s "${SUMMARY_ROOT}/summary.json"
test -s "${SUMMARY_ROOT}/summary.md"
