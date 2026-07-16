#!/usr/bin/env bash
set -euo pipefail

WAIT_PID="${WAIT_PID:-}"
REMOTE_HOST="${REMOTE_HOST:-spark-2}"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_M1960_ROOT="${REMOTE_M1960_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
REMOTE_M1963_ROOT="${REMOTE_M1963_ROOT:-/home/huoju/leask/runs/ii42-m1963-m190-bmp-full15-v1}"
LOCAL_M1960_ROOT="${LOCAL_M1960_ROOT:-/Volumes/Betty/II42/m1960-historical-selftrain-replay-v1}"
LOCAL_M1963_ROOT="${LOCAL_M1963_ROOT:-/Volumes/Betty/II42/m1963-m190-bmp-full15-v1}"
SYNC_SCRIPT="${SYNC_SCRIPT:-${REPO_ROOT}/scripts/sync_m1960_surfaces_local.sh}"
ARCHIVE_SCRIPT="${ARCHIVE_SCRIPT:-${REPO_ROOT}/scripts/archive_m1963_bmp_index_local.sh}"
SUMMARIZER="${SUMMARIZER:-${REPO_ROOT}/scripts/summarize_m1963_m190_bmp_full15.py}"
OUTPUT_REPORT="${OUTPUT_REPORT:-${REPO_ROOT}/docs/research-reports/m1900-m1999/ii42-m1963-m190-bmp-full15-report.md}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SSH_BIN="${SSH_BIN:-ssh}"
RSYNC_BIN="${RSYNC_BIN:-rsync}"
CHECKPOINT_SHA256="49dfd1e8de9cbbe270c1f98793157101f1892cf3dd32d10033ead66d47e2360b"
RSYNC_RSH="ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=none"
RSYNC_RSH+=" -o ServerAliveInterval=60 -o ServerAliveCountMax=5"

if [[ ! "${WAIT_PID}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'WAIT_PID must be a positive process ID\n' >&2
    exit 64
fi

for path in "${SYNC_SCRIPT}" "${ARCHIVE_SCRIPT}" "${SUMMARIZER}"; do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1963 finalizer input: %s\n' "${path}" >&2
        exit 66
    fi
done

ssh_options=(
    -o BatchMode=yes
    -o ControlMaster=no
    -o ControlPath=none
    -o ServerAliveInterval=60
    -o ServerAliveCountMax=5
    -T
)
if "${SSH_BIN}" "${ssh_options[@]}" "${REMOTE_HOST}" \
    "kill -0 '${WAIT_PID}'" 2>/dev/null; then
    printf '[m1963-finalize] waiting for remote pid=%s\n' "${WAIT_PID}"
    "${SSH_BIN}" "${ssh_options[@]}" "${REMOTE_HOST}" \
        "tail --pid='${WAIT_PID}' -f /dev/null"
fi

printf '[m1963-finalize] syncing and validating MSMARCO surface\n'
REMOTE_HOST="${REMOTE_HOST}" \
REMOTE_RUN_ROOT="${REMOTE_M1960_ROOT}" \
LOCAL_RUN_ROOT="${LOCAL_M1960_ROOT}" \
DATASETS=msmarco \
    bash "${SYNC_SCRIPT}"

remote_summary="${REMOTE_M1963_ROOT}/runs/msmarco/summary.json"
local_summary_dir="${LOCAL_M1963_ROOT}/msmarco"
local_summary="${local_summary_dir}/summary.json"
mkdir -p "${local_summary_dir}"
"${RSYNC_BIN}" -a --partial \
    -e "${RSYNC_RSH}" \
    "${REMOTE_HOST}:${remote_summary}" \
    "${local_summary}"

"${PYTHON_BIN}" - "${local_summary}" "${CHECKPOINT_SHA256}" <<'PY'
import json
import sys

path, expected_checkpoint = sys.argv[1:]
with open(path, encoding='utf-8') as handle:
    payload = json.load(handle)
if payload.get('schema') != 'm1963_m190_bmp_quality_v1':
    raise SystemExit('invalid MSMARCO M1963 summary schema')
if payload.get('dataset') != 'msmarco':
    raise SystemExit('invalid MSMARCO M1963 dataset')
if payload.get('checkpoint_sha256') != expected_checkpoint:
    raise SystemExit('invalid MSMARCO M1963 checkpoint')
if payload.get('quality_surface') != 'all_queries_official_bmp_top1000':
    raise SystemExit('invalid MSMARCO M1963 quality surface')
gate = payload.get('gate', {})
if not gate.get('exactness_pass'):
    raise SystemExit('MSMARCO M1963 exactness gate failed')
if not gate.get('sample_recall_retention_pass'):
    raise SystemExit('MSMARCO M1963 quantization gate failed')
PY

printf '[m1963-finalize] archiving verified MSMARCO BMP index\n'
REMOTE_HOST="${REMOTE_HOST}" \
REMOTE_ROOT="${REMOTE_M1963_ROOT}" \
ARCHIVE_ROOT="${LOCAL_M1963_ROOT}/index-archive" \
    bash "${ARCHIVE_SCRIPT}" msmarco

printf '[m1963-finalize] compiling exact-BMP full15 matrix\n'
cd "${REPO_ROOT}"
"${PYTHON_BIN}" "${SUMMARIZER}" \
    --run-root "${LOCAL_M1963_ROOT}" \
    --surface-root "${LOCAL_M1960_ROOT}/surfaces" \
    --output-json "${LOCAL_M1963_ROOT}/m1963_full15_matrix.json" \
    --output-report "${OUTPUT_REPORT}"
