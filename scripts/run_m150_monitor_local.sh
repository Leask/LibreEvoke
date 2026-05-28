#!/usr/bin/env bash

set -euo pipefail

SPARK_HOST=${SPARK_HOST:-huoju@100.123.2.95}
HOMEAI_HOST=${HOMEAI_HOST:-huoju@100.86.174.112}
INTERVAL_SECONDS=${INTERVAL_SECONDS:-600}
LOG_PATH=${LOG_PATH:-results/sae/m150/m150_monitor.log}
STATE_PATH=${STATE_PATH:-results/sae/m150/m150_monitor_state.txt}

SPARK_ROOT=${SPARK_ROOT:-/home/huoju/leask/runs/m150-beir-full-pplx}
HOMEAI_ROOT=${HOMEAI_ROOT:-/home/huoju/leask/runs/m150-beir-full-pplx-homeai}

mkdir -p "$(dirname "$LOG_PATH")"

remote_snapshot() {
    local host=$1
    local root=$2
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
        HOST_LABEL="$host" ROOT="$root" bash -s <<'REMOTE'
set -euo pipefail
echo "host=$HOST_LABEL"
echo "gpu="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
    --format=csv,noheader,nounits 2>/dev/null || true
echo "sessions="
tmux ls 2>/dev/null | grep -E 'm150|bm25sae_m150' || true
echo "markers="
find "$ROOT" -maxdepth 2 -name .materialized_done -print 2>/dev/null \
    | sort || true
echo "artifact_sizes="
find "$ROOT" -maxdepth 2 -name documents.jsonl -print 2>/dev/null \
    | sort \
    | while read -r path; do
        bytes=$(stat -c %s "$path" 2>/dev/null || echo 0)
        printf '%s bytes=%s\n' "$path" "$bytes"
    done
echo "recent_errors="
find /home/huoju/leask/logs -maxdepth 1 \
    -name 'bm25sae_m150_materialize_*.log' -print 2>/dev/null \
    | sort \
    | tail -n 8 \
    | while read -r path; do
        if grep -E 'Traceback|error:|Error|CUDA out of memory|Killed' \
            "$path" >/dev/null 2>&1; then
            echo "$path"
            grep -E 'Traceback|error:|Error|CUDA out of memory|Killed' \
                "$path" | tail -n 3 || true
        fi
    done
REMOTE
}

notify_change() {
    local message=$1
    if command -v osascript >/dev/null 2>&1; then
        osascript -e \
            "display notification \"$message\" with title \"M150 monitor\"" \
            >/dev/null 2>&1 || true
    fi
}

snapshot_once() {
    local now
    now=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
    {
        echo "===== $now ====="
        echo "local_sessions="
        tmux ls 2>/dev/null | grep -E 'm150|bm25sae_m150' || true
        echo "--- spark ---"
        remote_snapshot "$SPARK_HOST" "$SPARK_ROOT"
        echo "--- homeai ---"
        remote_snapshot "$HOMEAI_HOST" "$HOMEAI_ROOT"
    } >>"$LOG_PATH" 2>&1

    local new_state
    new_state=$(
        {
            find "$HOME" -maxdepth 0 >/dev/null 2>&1 || true
            tail -n 220 "$LOG_PATH" \
                | grep -E '^\S+/.materialized_done$|^remote_session_done$|^recent_errors=' \
                || true
        } | shasum -a 256 | awk '{print $1}'
    )
    local old_state=''
    if [ -f "$STATE_PATH" ]; then
        old_state=$(cat "$STATE_PATH")
    fi
    if [ "$new_state" != "$old_state" ]; then
        echo "$new_state" >"$STATE_PATH"
        notify_change "M150 status changed; check $LOG_PATH"
    fi
}

while true; do
    snapshot_once
    sleep "$INTERVAL_SECONDS"
done
