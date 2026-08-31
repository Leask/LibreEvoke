#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  scripts/run_bm25v_q300_safe.sh <rq|q4> <dataset>

Runs one BM25v q300 parity dataset at a time with conservative local-machine
resource limits. Artifacts are kept under BM25V_BASE_DIR. On this Mac the
default is /Volumes/Betty/tmp; on Linux the default is ~/var/tmp.

Examples:
  scripts/run_bm25v_q300_safe.sh q4 arguana
  scripts/run_bm25v_q300_safe.sh rq scifact

Useful environment overrides:
  BM25V_BASE_DIR=/home/leask/var/tmp/psql_bm25s/bm25v/safe-q300
  BM25V_FIXTURE_ROOT=/home/leask/var/tmp/psql_bm25s/bm25v/fixtures/...
  BM25V_QUERY_LIMIT=5
  BM25V_QUERY_INDICES=0-4
  BM25V_ADMIN_DSN='dbname=postgres'
EOF
}

if [ "$#" -ne 2 ]; then
    usage >&2
    exit 2
fi

mode="$1"
dataset="$2"

case "$mode" in
    rq|q4)
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -n "${BM25V_BASE_DIR:-}" ]; then
    base="${BM25V_BASE_DIR}"
elif [ -d "/Volumes/Betty/tmp" ]; then
    base="/Volumes/Betty/tmp/psql_bm25s/bm25v/safe-q300"
else
    base="${HOME}/var/tmp/psql_bm25s/bm25v/safe-q300"
fi

run_root="${base}/${mode}/${dataset}"
lock_root="${base}/locks"
lock_dir="${lock_root}/${mode}.lock"

mkdir -p "${run_root}/"{artifacts,logs,outputs,tmp,work} "${lock_root}"

if ! mkdir "${lock_dir}" 2>/dev/null; then
    echo "another ${mode} safe q300 run is active: ${lock_dir}" >&2
    exit 1
fi
trap 'rmdir "${lock_dir}" 2>/dev/null || true' EXIT

extra_args=()
if [ "${mode}" = "q4" ]; then
    extra_args=(--no-rq-affine --affine-quant-bits 4)
fi

query_limit="${BM25V_QUERY_LIMIT:-300}"
max_load1="${BM25V_MAX_LOAD1:-6}"
min_memory_free_percent="${BM25V_MIN_MEMORY_FREE_PERCENT:-40}"
resource_sleep_seconds="${BM25V_RESOURCE_SLEEP_SECONDS:-30}"
sql_surface="${BM25V_SQL_SURFACE:-public-wrapper}"
admin_dsn="${BM25V_ADMIN_DSN:-dbname=postgres}"

runner=(
    python3
    scripts/benchmark_bm25v_source_union_v0_parity.py
    --datasets "${dataset}"
    --docs-limit 5000
    --query-limit "${query_limit}"
    --top-k 100
    --sql-surface "${sql_surface}"
    --scheduler source_aware_verify_rq_affine
    --continue-on-failure
    --admin-dsn "${admin_dsn}"
    --max-load1 "${max_load1}"
    --min-memory-free-percent "${min_memory_free_percent}"
    --resource-check-sleep-seconds "${resource_sleep_seconds}"
    --work-root "${run_root}/work"
    --output "${run_root}/outputs/${dataset}.json"
    --artifact-dir "${run_root}/artifacts"
)

if [ -n "${BM25V_DSN:-}" ]; then
    runner+=(--dsn "${BM25V_DSN}")
fi

if [ -n "${BM25V_FIXTURE_ROOT:-}" ]; then
    runner+=(--fixture-root "${BM25V_FIXTURE_ROOT}")
fi

if [ -n "${BM25V_QUERY_INDICES:-}" ]; then
    runner+=(--query-indices "${BM25V_QUERY_INDICES}")
fi

export TMPDIR="${run_root}/tmp"
cd "${repo_root}"

echo "safe q300 run: mode=${mode} dataset=${dataset}"
echo "query limit: ${query_limit}"
echo "fixture root: ${BM25V_FIXTURE_ROOT:-<export from dsn>}"
echo "output: ${run_root}/outputs/${dataset}.json"
echo "log: ${run_root}/logs/${dataset}.log"

if command -v taskpolicy >/dev/null 2>&1; then
    taskpolicy -b nice -n 19 "${runner[@]}" "${extra_args[@]}" \
        2>&1 | tee "${run_root}/logs/${dataset}.log"
else
    nice -n 19 "${runner[@]}" "${extra_args[@]}" \
        2>&1 | tee "${run_root}/logs/${dataset}.log"
fi
