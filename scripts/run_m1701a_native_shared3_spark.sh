#!/usr/bin/env bash
set -euo pipefail

M1640_ROOT=${M1640_ROOT:-/home/huoju/leask/runs/ii42-m1640-splade-control-v1}
M1701_ROOT=${M1701_ROOT:-/home/huoju/leask/runs/ii42-m1701-listwise-hard-negative-v1}
M1640_RUNNER=${M1640_RUNNER:-${M1640_ROOT}/source/scripts/run_m1640_splade_engine_control_spark.sh}
MODEL_PATH=${MODEL_PATH:-${M1701_ROOT}/models/m1701a-step3}
SELECTION_SUMMARY=${SELECTION_SUMMARY:-${M1701_ROOT}/runs/m1701a-depth-selection-v1/summary.json}
RUN_NAME=${RUN_NAME:-m1701a-step3-shared3-v1}
OUTPUT_DIR=${OUTPUT_DIR:-${M1701_ROOT}/native/runs/${RUN_NAME}}
CACHE_DIR=${CACHE_DIR:-${M1701_ROOT}/native/cache/${RUN_NAME}}
LOG_DIR=${LOG_DIR:-${M1701_ROOT}/native/logs}

required=(
    "${M1640_RUNNER}"
    "${MODEL_PATH}/model.safetensors"
    "${MODEL_PATH}/config.json"
    "${SELECTION_SUMMARY}"
)
for path in "${required[@]}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1701A native input: %s\n' "${path}" >&2
        exit 66
    fi
done
python3 - "${SELECTION_SUMMARY}" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding='utf-8'))
if payload.get('schema') != 'm1701a_depth_checkpoint_selection_v1':
    raise SystemExit('unexpected M1701A selection summary schema')
if payload.get('decision') != 'authorize_m1701a_selected_native_shared3':
    raise SystemExit('M1701A depth selector did not authorize native shared3')
if payload.get('selected_step') != 3:
    raise SystemExit('M1701A native wrapper is locked to selected step 3')
PY

mkdir -p "${LOG_DIR}"
exec env \
    RUN_ROOT="${M1640_ROOT}" \
    RUN_NAME="${RUN_NAME}" \
    OUTPUT_DIR="${OUTPUT_DIR}" \
    CACHE_DIR="${CACHE_DIR}" \
    LOG_DIR="${LOG_DIR}" \
    MODEL_PATH="${MODEL_PATH}" \
    MODEL_ID='ii42/m1701a-projected-sparse' \
    MODEL_REVISION='m1701a-step3' \
    DATASETS='nfcorpus,scifact,fiqa' \
    ENGINE_ONLY=1 \
    CLEARML_PROJECT='II42/M1701' \
    CLEARML_TASK="${RUN_NAME}" \
    bash "${M1640_RUNNER}"
