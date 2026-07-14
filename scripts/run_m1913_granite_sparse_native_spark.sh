#!/usr/bin/env bash
set -euo pipefail

M1900_BASE="${M1900_BASE:-/home/huoju/leask/runs/ii42-m1900-paper-native-learned-sparse-v1}"
M1910_BASE="${M1910_BASE:-/home/huoju/leask/runs/ii42-m1910-latent-terms-native-bmp-v1}"
RUN_ROOT="${RUN_ROOT:-/home/huoju/leask/runs/ii42-m1913-granite-30m-sparse-native-v1}"
SOURCE_DIR="${SOURCE_DIR:-${M1900_BASE}/source}"
MODEL_REVISION="${MODEL_REVISION:-ad82b1fd09541c998c8d45045d601c51fdb8a9b7}"
MODEL_PATH="${MODEL_PATH:-/home/huoju/leask/hf_cache/hub/models--ibm-granite--granite-embedding-30m-sparse/snapshots/${MODEL_REVISION}}"
DATA_ROOT="${DATA_ROOT:-/home/huoju/leask/runs/ii42-m310b-official-roots-v1}"
SURFACE_DIR="${SURFACE_DIR:-${RUN_ROOT}/surface}"
INDEX_PATH="${INDEX_PATH:-${RUN_ROOT}/index/fiqa-b16-u32.bmp}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_ROOT}/run}"
LOG_DIR="${LOG_DIR:-${RUN_ROOT}/logs}"
LOCK_DIR="${LOCK_DIR:-${RUN_ROOT}/locks}"
PY_IMAGE="${PY_IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"
RUST_IMAGE="${RUST_IMAGE:-rust:1.88-bookworm}"
PYTHON="${PYTHON:-${M1900_BASE}/venv/bin/python}"
BMP_PYTHON="${BMP_PYTHON:-${M1910_BASE}/bmp/venv/bin/python}"
BMP_SCRIPT="${BMP_SCRIPT:-${M1910_BASE}/bmp/source/scripts/benchmark_m1660_official_bmp.py}"
BMP_PATCH="${BMP_PATCH:-${M1910_BASE}/bmp/source/patches/bmp-0.2-exact-topk.patch}"

required=(
    "${SOURCE_DIR}/scripts/prepare_m1913_granite_sparse_bmp_surface.py"
    "${MODEL_PATH}/config.json"
    "${MODEL_PATH}/model.safetensors"
    "${DATA_ROOT}/fiqa/documents.input.jsonl"
    "${DATA_ROOT}/fiqa/queries.input.jsonl"
    "${DATA_ROOT}/fiqa/quality_qrels.json"
    "${BMP_SCRIPT}"
    "${BMP_PATCH}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1913 input: %s\n' "${path}" >&2
        exit 66
    fi
done
for python_path in "${PYTHON}" "${BMP_PYTHON}"; do
    if [[ ! -L "${python_path}" && ! -x "${python_path}" ]]; then
        printf 'missing M1913 container Python: %s\n' "${python_path}" >&2
        exit 66
    fi
done

mkdir -p "${LOG_DIR}" "${LOCK_DIR}" "$(dirname "${INDEX_PATH}")"
exec 9>"${LOCK_DIR}/m1913-granite-native.lock"
if ! flock -n 9; then
    printf 'another M1913 runner owns the experiment lock\n' >&2
    exit 75
fi

if [[ ! -s "${SURFACE_DIR}/summary.json" ]]; then
    if [[ -e "${SURFACE_DIR}" ]]; then
        printf 'incomplete M1913 surface directory: %s\n' "${SURFACE_DIR}" >&2
        exit 73
    fi
    docker run --rm --gpus all --ipc=host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "${SOURCE_DIR}" \
        "${PY_IMAGE}" \
        "${PYTHON}" \
        scripts/prepare_m1913_granite_sparse_bmp_surface.py \
        --model-path "${MODEL_PATH}" \
        --data-root "${DATA_ROOT}" \
        --output-dir "${SURFACE_DIR}" \
        2>&1 | tee "${LOG_DIR}/surface.log"
fi

if [[ -s "${OUTPUT_DIR}/summary.json" ]]; then
    printf 'M1913 native closure already complete: %s\n' "${OUTPUT_DIR}"
    exit 0
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
    printf 'incomplete M1913 BMP output directory: %s\n' "${OUTPUT_DIR}" >&2
    exit 73
fi

docker run --rm \
    -v /home/huoju/leask:/home/huoju/leask \
    -w "${M1910_BASE}/bmp/source/scripts" \
    "${RUST_IMAGE}" \
    "${BMP_PYTHON}" \
    "${BMP_SCRIPT}" \
    --documents "${SURFACE_DIR}/fiqa.documents.npz" \
    --queries "${SURFACE_DIR}/fiqa.queries.npz" \
    --document-ids "${SURFACE_DIR}/fiqa.document_ids.txt" \
    --query-ids "${SURFACE_DIR}/fiqa.query_ids.txt" \
    --qrels "${SURFACE_DIR}/fiqa.quality_qrels.json" \
    --float-reference "${SURFACE_DIR}/float_reference.json" \
    --engine-patch "${BMP_PATCH}" \
    --index "${INDEX_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    2>&1 | tee "${LOG_DIR}/benchmark.log"

test -s "${OUTPUT_DIR}/summary.json"
test -s "${OUTPUT_DIR}/summary.md"
