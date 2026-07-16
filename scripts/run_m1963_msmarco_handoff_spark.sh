#!/usr/bin/env bash
set -euo pipefail

WAIT_PID="${WAIT_PID:-}"
M1960_ROOT="${M1960_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
M1963_ROOT="${M1963_ROOT:-/home/huoju/leask/runs/ii42-m1963-m190-bmp-full15-v1}"
SOURCE_DIR="${SOURCE_DIR:-${M1963_ROOT}/source}"
VERIFY_SCRIPT="${VERIFY_SCRIPT:-${SOURCE_DIR}/verify_m1960_surface_manifest.py}"
RUNNER="${RUNNER:-${SOURCE_DIR}/run_m1963_m190_bmp_full15_spark.sh}"
SURFACE_DIR="${M1960_ROOT}/surfaces/msmarco"
MEMINFO_PATH="${MEMINFO_PATH:-/proc/meminfo}"
MIN_MEM_AVAILABLE_GIB="${MIN_MEM_AVAILABLE_GIB:-104}"

if [[ ! "${WAIT_PID}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'WAIT_PID must be a positive process ID\n' >&2
    exit 64
fi
if [[ ! "${MIN_MEM_AVAILABLE_GIB}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'MIN_MEM_AVAILABLE_GIB must be a positive integer\n' >&2
    exit 64
fi

for path in "${VERIFY_SCRIPT}" "${RUNNER}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1963 handoff input: %s\n' "${path}" >&2
        exit 66
    fi
done

if kill -0 "${WAIT_PID}" 2>/dev/null; then
    printf '[m1963-handoff] waiting for upstream pid=%s\n' "${WAIT_PID}"
    tail --pid="${WAIT_PID}" -f /dev/null
fi

printf '[m1963-handoff] validating complete MSMARCO surface\n'
python3 "${VERIFY_SCRIPT}" \
    --surface-dir "${SURFACE_DIR}" \
    --dataset msmarco

available_kib="$(
    awk '$1 == "MemAvailable:" {print $2}' "${MEMINFO_PATH}"
)"
if [[ ! "${available_kib}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'cannot read MemAvailable from %s\n' "${MEMINFO_PATH}" >&2
    exit 69
fi
required_kib=$((MIN_MEM_AVAILABLE_GIB * 1024 * 1024))
if (( available_kib < required_kib )); then
    printf 'MSMARCO exact-BMP requires %s GiB available; found %.2f GiB\n' \
        "${MIN_MEM_AVAILABLE_GIB}" \
        "$(awk -v kib="${available_kib}" 'BEGIN {print kib / 1048576}')" \
        >&2
    exit 75
fi

printf '[m1963-handoff] starting exact-BMP MSMARCO replay\n'
DATASETS=msmarco bash "${RUNNER}"
