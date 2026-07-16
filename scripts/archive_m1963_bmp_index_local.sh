#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
    printf 'usage: %s DATASET\n' "$0" >&2
    exit 64
fi

dataset="$1"
remote_host="${REMOTE_HOST:-spark-1}"
remote_root="${REMOTE_ROOT:-/home/huoju/leask/runs/ii42-m1963-m190-bmp-full15-v1}"
archive_root="${ARCHIVE_ROOT:-/Volumes/Betty/II42/m1963-m190-bmp-full15-v1/index-archive}"
zstd_threads="${ZSTD_THREADS:-4}"
default_checkpoint_sha256="49dfd1e8de9cbbe270c1f98793157101f1892cf3dd32d10033ead66d47e2360b"
expected_checkpoint_sha256="${EXPECTED_CHECKPOINT_SHA256:-${default_checkpoint_sha256}}"
remote_index="${remote_root}/indexes/${dataset}-b16-u32.bmp"
remote_summary="${remote_root}/runs/${dataset}/summary.json"
archive="${archive_root}/${dataset}-b16-u32.bmp.zst"
partial="${archive_root}/.${dataset}-b16-u32.bmp.zst.partial"
manifest="${archive}.manifest.json"

mkdir -p "${archive_root}"
if [[ ! "${zstd_threads}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'ZSTD_THREADS must be a positive integer\n' >&2
    exit 64
fi
if [[ -e "${archive}" || -e "${manifest}" ]]; then
    printf 'refusing to overwrite M1963 archive: %s\n' "${archive}" >&2
    exit 73
fi

read -r expected_bytes expected_path row_decision < <(
    ssh -o ControlMaster=no -o ControlPath=none -T "${remote_host}" \
        python3 - "${remote_summary}" "${dataset}" \
        "${expected_checkpoint_sha256}" <<'PY'
import json
import sys

path, dataset, expected_checkpoint = sys.argv[1:]
payload = json.load(open(path, encoding='utf-8'))
if payload.get('schema') != 'm1963_m190_bmp_quality_v1':
    raise SystemExit('invalid M1963 summary schema')
if payload.get('dataset') != dataset:
    raise SystemExit('M1963 summary dataset mismatch')
decision = payload.get('decision')
if decision not in {
    'accept_dataset_native_raw_m190',
    'retain_quality_diagnose_engine_cost',
}:
    raise SystemExit('M1963 row quality surface is invalid')
gate = payload.get('gate', {})
if not gate.get('exactness_pass'):
    raise SystemExit('M1963 exactness gate failed')
if not gate.get('sample_recall_retention_pass'):
    raise SystemExit('M1963 quantization gate failed')
if payload.get('checkpoint_sha256') != expected_checkpoint:
    raise SystemExit('M1963 checkpoint digest mismatch')
print(payload['index']['bytes'], payload['index']['path'], decision)
PY
)
if [[ "${expected_path}" != "${remote_index}" ]]; then
    printf 'M1963 index path mismatch: %s\n' "${expected_path}" >&2
    exit 65
fi

remote_bytes=$(
    ssh -o ControlMaster=no -o ControlPath=none -T "${remote_host}" \
        stat -c %s "${remote_index}"
)
if [[ "${remote_bytes}" != "${expected_bytes}" ]]; then
    printf 'M1963 index size mismatch: expected=%s actual=%s\n' \
        "${expected_bytes}" "${remote_bytes}" >&2
    exit 65
fi
remote_sha=$(
    ssh -o ControlMaster=no -o ControlPath=none -T "${remote_host}" \
        sha256sum "${remote_index}" | awk '{print $1}'
)

rm -f "${partial}"
ssh -o ControlMaster=no -o ControlPath=none -T "${remote_host}" \
    zstd -T"${zstd_threads}" -3 -q -c "${remote_index}" > "${partial}"
zstd -q -t "${partial}"
local_sha=$(
    zstd -q -d -c "${partial}" | shasum -a 256 | awk '{print $1}'
)
if [[ "${local_sha}" != "${remote_sha}" ]]; then
    printf 'M1963 archive SHA mismatch\n' >&2
    exit 65
fi

mv "${partial}" "${archive}"
compressed_bytes=$(stat -f %z "${archive}")
compressed_sha=$(shasum -a 256 "${archive}" | awk '{print $1}')
python3 - "${manifest}" "${dataset}" "${remote_index}" \
    "${remote_bytes}" "${remote_sha}" "${compressed_bytes}" \
    "${compressed_sha}" "${zstd_threads}" "${row_decision}" <<'PY'
import json
import sys
from pathlib import Path

(
    path,
    dataset,
    remote_source,
    raw_bytes,
    raw_sha,
    compressed_bytes,
    compressed_sha,
    zstd_threads,
    row_decision,
) = sys.argv[1:]
payload = {
    'schema': 'm1963_bmp_index_archive_v1',
    'dataset': dataset,
    'remote_source': remote_source,
    'row_decision': row_decision,
    'uncompressed_bytes': int(raw_bytes),
    'uncompressed_sha256': raw_sha,
    'compressed_bytes': int(compressed_bytes),
    'compressed_sha256': compressed_sha,
    'compression': 'zstd-level-3',
    'compression_threads': int(zstd_threads),
    'verified': True,
}
Path(path).write_text(
    json.dumps(payload, indent=2, sort_keys=True) + '\n',
    encoding='utf-8',
)
PY

ssh -o ControlMaster=no -o ControlPath=none -T "${remote_host}" \
    rm -f "${remote_index}" "${remote_index}.manifest.json"
cat "${manifest}"
