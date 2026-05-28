#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
SPARK_HOST=${SPARK_HOST:-huoju@100.123.2.95}
HOMEAI_HOST=${HOMEAI_HOST:-huoju@100.86.174.112}
XIAONI_HOST=${XIAONI_HOST:-xiaoni-mbp.local}
ASA_HOST=${ASA_HOST:-asa}
INTERVAL_SECONDS=${INTERVAL_SECONDS:-600}
ENABLE_SPARK_CONTINUATION=${ENABLE_SPARK_CONTINUATION:-0}

SPARK_ROOT=${SPARK_ROOT:-/home/huoju/leask/runs/m150-beir-full-pplx}
HOMEAI_ROOT=${HOMEAI_ROOT:-/home/huoju/leask/runs/m150-beir-full-pplx-homeai}
ASA_ROOT=${ASA_ROOT:-/home/leask/dev/runs/m150-beir-full-pplx-asa}
ASA_REPO_DIR=${ASA_REPO_DIR:-/home/leask/dev/psql_bm25s_sae}
ASA_REMOTE_ROOT=${ASA_REMOTE_ROOT:-/home/leask/dev}
LOCAL_EMBED_ROOT=${LOCAL_EMBED_ROOT:-/Volumes/Betty/Tmp/m150-beir-embedded-local}
LOCAL_PREPARED_ROOT=${LOCAL_PREPARED_ROOT:-/Volumes/Betty/Tmp/m150-beir-prepared-local}
LOCAL_XIAONI_EMBED_ROOT=${LOCAL_XIAONI_EMBED_ROOT:-/Volumes/Betty/Tmp/m150-beir-embedded-from-xiaoni}
XIAONI_EMBED_ROOT=${XIAONI_EMBED_ROOT:-/Users/leask/Tmp/m150-beir-embedded-xiaoni}
XIAONI_INPUT_ROOT=${XIAONI_INPUT_ROOT:-/Users/leask/Tmp/m150-beir-prepared-xiaoni}
LOCAL_XIAONI_INPUT_ROOT=${LOCAL_XIAONI_INPUT_ROOT:-/Volumes/Betty/Tmp/m150-beir-prepared-from-xiaoni}
LOCAL_MPS_QUEUE=${LOCAL_MPS_QUEUE:-"cqadupstack"}

LOG_ROOT=${LOG_ROOT:-$REPO_ROOT/results/sae/m150}
LOG_PATH=${LOG_PATH:-$LOG_ROOT/m150_autopilot.log}
LOCK_DIR=${LOCK_DIR:-$LOG_ROOT/.m150_autopilot.lock}
MODE=${1:-loop}

mkdir -p "$LOG_ROOT"

log() {
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*" \
        | tee -a "$LOG_PATH"
}

local_tmux_has() {
    tmux has-session -t "$1" >/dev/null 2>&1
}

remote_tmux_has() {
    local host=$1
    local session=$2
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" \
        "tmux has-session -t '$session' >/dev/null 2>&1"
}

spark_done() {
    local dataset=$1
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$SPARK_HOST" \
        "test -f '$SPARK_ROOT/$dataset/.materialized_done'"
}

local_done() {
    local root=$1
    local dataset=$2
    test -f "$root/$dataset/.materialized_done"
}

xiaoni_done() {
    local dataset=$1
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$XIAONI_HOST" \
        "test -f '$XIAONI_EMBED_ROOT/$dataset/.materialized_done'"
}

homeai_done() {
    local dataset=$1
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOMEAI_HOST" \
        "test -f '$HOMEAI_ROOT/$dataset/.materialized_done'"
}

asa_done() {
    local dataset=$1
    ssh -o BatchMode=yes -o ConnectTimeout=8 "$ASA_HOST" \
        "test -f '$ASA_ROOT/$dataset/.materialized_done'"
}

safe_name() {
    local value=$1
    value=${value//[^A-Za-z0-9_]/_}
    printf '%s' "$value"
}

prepared_input_root() {
    local dataset=$1
    if [ -s "$LOCAL_XIAONI_INPUT_ROOT/$dataset/documents.input.jsonl" ]; then
        printf '%s' "$LOCAL_XIAONI_INPUT_ROOT"
        return
    fi
    if [ -s "$LOCAL_PREPARED_ROOT/$dataset/documents.input.jsonl" ]; then
        printf '%s' "$LOCAL_PREPARED_ROOT"
        return
    fi
    return 1
}

local_mps_active() {
    tmux ls 2>/dev/null | grep -E 'm150_embed_.*_local_mps' >/dev/null
}

start_next_local_mps() {
    local dataset input_root session safe_dataset
    if local_mps_active; then
        return
    fi
    for dataset in $LOCAL_MPS_QUEUE; do
        if spark_done "$dataset" || local_done "$LOCAL_EMBED_ROOT" "$dataset"; then
            continue
        fi
        if ! input_root=$(prepared_input_root "$dataset"); then
            log "skip local MPS $dataset: prepared input not found"
            continue
        fi
        safe_dataset=$(safe_name "$dataset")
        session="m150_embed_${safe_dataset}_local_mps"
        log "start local MPS embedding for $dataset"
        (
            cd "$REPO_ROOT"
            DATASET="$dataset" \
                INPUT_ROOT="$input_root" \
                OUTPUT_ROOT="$LOCAL_EMBED_ROOT" \
                SESSION="$session" \
                BATCH_SIZE=8 \
                QUERY_BATCH_SIZE=16 \
                bash scripts/run_m150_embed_inputs_local_mps.sh
        ) >>"$LOG_PATH" 2>&1
        return
    done
}

ensure_local_sync_for_dataset() {
    local dataset=$1
    local safe_dataset session
    safe_dataset=$(safe_name "$dataset")
    session="m150_sync_${safe_dataset}_to_spark"
    if spark_done "$dataset" || local_tmux_has "$session"; then
        return
    fi
    log "ensure sync watcher for local MPS $dataset"
    tmux new-session -d -s "$session" \
        "bash -lc 'set -euo pipefail; \
src=\"$LOCAL_EMBED_ROOT/$dataset\"; \
dst=\"$SPARK_HOST:$SPARK_ROOT/$dataset/\"; \
while [ ! -f \"\$src/.materialized_done\" ]; do \
date; echo waiting_${safe_dataset}_local_mps; sleep 120; done; \
rsync -a --exclude=.materialized_done --info=progress2 \"\$src/\" \"\$dst\"; \
ssh \"$SPARK_HOST\" touch \"$SPARK_ROOT/$dataset/.materialized_done\"; \
echo synced_${safe_dataset}_to_spark' \
2>&1 | tee '$LOG_ROOT/$session.log'"
}

ensure_local_sync_queue() {
    local dataset
    for dataset in $LOCAL_MPS_QUEUE; do
        ensure_local_sync_for_dataset "$dataset"
    done
}

start_local_cqadupstack() {
    local dataset=cqadupstack
    local session=m150_embed_cqadupstack_local_mps
    if spark_done "$dataset" || local_done "$LOCAL_EMBED_ROOT" "$dataset"; then
        return
    fi
    if local_tmux_has "$session"; then
        return
    fi
    log "start local MPS embedding for $dataset"
    (
        cd "$REPO_ROOT"
        DATASET="$dataset" \
            INPUT_ROOT="$LOCAL_XIAONI_INPUT_ROOT" \
            OUTPUT_ROOT="$LOCAL_EMBED_ROOT" \
            SESSION="$session" \
            BATCH_SIZE=8 \
            QUERY_BATCH_SIZE=16 \
            bash scripts/run_m150_embed_inputs_local_mps.sh
    ) >>"$LOG_PATH" 2>&1
}

start_xiaoni_webis() {
    local dataset=webis-touche2020
    local session=m150_embed_webis_touche2020_xiaoni_mps
    if spark_done "$dataset" || xiaoni_done "$dataset"; then
        return
    fi
    if remote_tmux_has "$XIAONI_HOST" "$session"; then
        return
    fi
    log "start xiaoni MPS embedding for $dataset"
    scp "$REPO_ROOT/scripts/run_m150_embed_inputs_local_mps.sh" \
        "$XIAONI_HOST:/Users/leask/Documents/II/psql_bm25s_sae/scripts/run_m150_embed_inputs_local_mps.sh" \
        >>"$LOG_PATH" 2>&1
    ssh "$XIAONI_HOST" \
        "chmod +x /Users/leask/Documents/II/psql_bm25s_sae/scripts/run_m150_embed_inputs_local_mps.sh && \
cd /Users/leask/Documents/II/psql_bm25s_sae && \
DATASET='$dataset' \
VENV=/Users/leask/Tmp/m150-embed-venv \
INPUT_ROOT='$XIAONI_INPUT_ROOT' \
OUTPUT_ROOT='$XIAONI_EMBED_ROOT' \
LOG_ROOT=/Users/leask/Tmp/m150-logs \
SESSION='$session' \
BATCH_SIZE=8 \
QUERY_BATCH_SIZE=16 \
bash scripts/run_m150_embed_inputs_local_mps.sh" \
        >>"$LOG_PATH" 2>&1
}

ensure_cqadupstack_sync() {
    local dataset=cqadupstack
    local session=m150_sync_cqadupstack_to_spark
    if spark_done "$dataset" || local_tmux_has "$session"; then
        return
    fi
    log "ensure sync watcher for $dataset"
    tmux new-session -d -s "$session" \
        "bash -lc 'set -euo pipefail; \
src=\"$LOCAL_EMBED_ROOT/$dataset\"; \
dst=\"$SPARK_HOST:$SPARK_ROOT/$dataset/\"; \
while [ ! -f \"\$src/.materialized_done\" ]; do \
date; echo waiting_${dataset}_local_mps; sleep 120; done; \
rsync -a --info=progress2 \"\$src/\" \"\$dst\"; \
ssh \"$SPARK_HOST\" touch \"$SPARK_ROOT/$dataset/.materialized_done\"; \
echo synced_${dataset}_to_spark' \
2>&1 | tee '$LOG_ROOT/$session.log'"
}

ensure_webis_sync() {
    local dataset=webis-touche2020
    local session=m150_sync_webis_from_xiaoni_to_spark
    if spark_done "$dataset" || local_tmux_has "$session"; then
        return
    fi
    log "ensure sync watcher for $dataset"
    tmux new-session -d -s "$session" \
        "bash -lc 'set -euo pipefail; \
remote_src=\"$XIAONI_EMBED_ROOT/$dataset\"; \
local_dst=\"$LOCAL_XIAONI_EMBED_ROOT/$dataset\"; \
while ! ssh \"$XIAONI_HOST\" test -f \"\$remote_src/.materialized_done\"; do \
date; echo waiting_${dataset}_xiaoni_mps; sleep 120; done; \
mkdir -p \"\$local_dst\"; \
rsync -a --exclude=.materialized_done --info=progress2 \
\"$XIAONI_HOST:\"\$remote_src/\" \"\$local_dst/\"; \
rsync -a --exclude=.materialized_done --info=progress2 \
\"\$local_dst/\" \"$SPARK_HOST:$SPARK_ROOT/$dataset/\"; \
ssh \"$SPARK_HOST\" touch \"$SPARK_ROOT/$dataset/.materialized_done\"; \
echo synced_${dataset}_to_spark' \
2>&1 | tee '$LOG_ROOT/$session.log'"
}

ensure_dbpedia_homeai() {
    local dataset=dbpedia-entity
    local session=m150_homeai_dbpedia_after_sync
    if spark_done "$dataset" || homeai_done "$dataset" \
        || local_tmux_has "$session"; then
        return
    fi
    log "ensure HomeAI GPU1 watcher for $dataset"
    tmux new-session -d -s "$session" \
        "bash -lc 'set -euo pipefail; \
while ! ssh -o BatchMode=yes -o ConnectTimeout=8 \"$HOMEAI_HOST\" \
test -f \"$HOMEAI_ROOT/$dataset/.prepared_input_synced\"; do \
date; echo waiting_homeai_${dataset}_input_sync; sleep 60; done; \
while ssh -o BatchMode=yes -o ConnectTimeout=8 \"$HOMEAI_HOST\" \
\"nvidia-smi --id=1 --query-compute-apps=pid --format=csv,noheader \
2>/dev/null | grep -q .\"; do \
date; echo waiting_homeai_gpu1_free; \
ssh \"$HOMEAI_HOST\" nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
--format=csv,noheader; sleep 300; done; \
cd \"$REPO_ROOT\"; \
DATASET=\"$dataset\" \
SPARK_HOST=\"$HOMEAI_HOST\" \
RUN_ROOT=\"$HOMEAI_ROOT\" \
IMAGE=nvcr.io/nvidia/pytorch:26.03-py3 \
DOCKER_GPUS=device=1 \
SKIP_PREPARE_IF_EXISTS=1 \
DOC_BATCH_SIZE=8 \
QUERY_BATCH_SIZE=16 \
PIP_INSTALL_EMBED_DEPS=1 \
bash scripts/run_m150_beir_materialize_dataset_spark.sh' \
2>&1 | tee '$LOG_ROOT/$session.log'"
}

ensure_dbpedia_sync() {
    local dataset=dbpedia-entity
    local session=m150_sync_dbpedia_from_homeai_to_spark
    if spark_done "$dataset" || local_tmux_has "$session"; then
        return
    fi
    log "ensure sync watcher for $dataset"
    tmux new-session -d -s "$session" \
        "bash -lc 'set -euo pipefail; \
src=\"$HOMEAI_ROOT/$dataset\"; dst=\"$SPARK_ROOT/$dataset\"; \
while ! ssh \"$HOMEAI_HOST\" test -f \"\$src/.materialized_done\"; do \
date; echo waiting_${dataset}_homeai_gpu1; sleep 300; done; \
ssh \"$SPARK_HOST\" mkdir -p \"\$dst\"; \
ssh \"$HOMEAI_HOST\" tar -C \"\$src\" -cf - \
documents.input.jsonl queries.input.jsonl documents.jsonl queries.jsonl \
m150_prepare_summary.json .materialized_done \
| ssh \"$SPARK_HOST\" tar -C \"\$dst\" -xf -; \
ssh \"$SPARK_HOST\" touch \"\$dst/.materialized_done\"; \
echo synced_${dataset}_to_spark' \
2>&1 | tee '$LOG_ROOT/$session.log'"
}

ensure_asa_fever_transfer() {
    local dataset=fever
    local session=m150_transfer_fever_to_asa
    if spark_done "$dataset" || asa_done "$dataset" \
        || local_tmux_has "$session"; then
        return
    fi
    if ssh -o BatchMode=yes -o ConnectTimeout=8 "$ASA_HOST" \
        "test -f '$ASA_ROOT/$dataset/.prepared_input_synced'"; then
        return
    fi
    log "ensure input transfer for $dataset to Asa"
    tmux new-session -d -s "$session" \
        "bash -lc 'set -euo pipefail; \
src=\"$LOCAL_PREPARED_ROOT/$dataset/\"; \
dst=\"$ASA_HOST:$ASA_ROOT/$dataset/\"; \
rsync -a --info=progress2 \"\$src\" \"\$dst\"; \
ssh \"$ASA_HOST\" touch \"$ASA_ROOT/$dataset/.prepared_input_synced\"; \
echo synced_${dataset}_input_to_asa' \
2>&1 | tee '$LOG_ROOT/$session.log'"
}

ensure_asa_fever() {
    local dataset=fever
    local session=m150_asa_fever_after_sync
    local remote_session=bm25sae_m150_materialize_fever
    if spark_done "$dataset" || asa_done "$dataset" \
        || local_tmux_has "$session" \
        || remote_tmux_has "$ASA_HOST" "$remote_session"; then
        return
    fi
    log "ensure Asa RTX 3090 materialization for $dataset"
    tmux new-session -d -s "$session" \
        "bash -lc 'set -euo pipefail; \
while ! ssh -o BatchMode=yes -o ConnectTimeout=8 \"$ASA_HOST\" \
test -f \"$ASA_ROOT/$dataset/.prepared_input_synced\"; do \
date; echo waiting_asa_${dataset}_input; sleep 60; done; \
cd \"$REPO_ROOT\"; \
DATASET=\"$dataset\" \
SPARK_HOST=\"$ASA_HOST\" \
REMOTE_ROOT=\"$ASA_REMOTE_ROOT\" \
REPO_DIR=\"$ASA_REPO_DIR\" \
RUNS_ROOT=\"$ASA_REMOTE_ROOT/runs\" \
RUN_ROOT=\"$ASA_ROOT\" \
IMAGE=nvcr.io/nvidia/pytorch:26.03-py3 \
DOCKER_GPUS=all \
SKIP_PREPARE_IF_EXISTS=1 \
DOC_BATCH_SIZE=8 \
QUERY_BATCH_SIZE=16 \
PIP_INSTALL_EMBED_DEPS=1 \
bash scripts/run_m150_beir_materialize_dataset_spark.sh' \
2>&1 | tee '$LOG_ROOT/$session.log'"
}

ensure_asa_fever_sync() {
    local dataset=fever
    local session=m150_sync_fever_from_asa_to_spark
    local boundary_session=m150_fever_boundary_merge
    if spark_done "$dataset" || local_tmux_has "$session" \
        || local_tmux_has "$boundary_session"; then
        return
    fi
    log "ensure sync watcher for $dataset from Asa to Spark"
    tmux new-session -d -s "$session" \
        "bash -lc 'set -euo pipefail; \
src=\"$ASA_ROOT/$dataset\"; dst=\"$SPARK_ROOT/$dataset\"; \
while ! ssh -o BatchMode=yes -o ConnectTimeout=8 \"$ASA_HOST\" \
test -f \"\$src/.materialized_done\"; do \
date; echo waiting_asa_${dataset}_materialized; sleep 300; done; \
ssh \"$SPARK_HOST\" mkdir -p \"\$dst\"; \
ssh \"$ASA_HOST\" tar -C \"\$src\" -cf - \
documents.input.jsonl queries.input.jsonl documents.jsonl queries.jsonl \
m150_prepare_summary.json .materialized_done \
| ssh \"$SPARK_HOST\" tar -C \"\$dst\" -xf -; \
ssh \"$SPARK_HOST\" touch \"\$dst/.materialized_done\"; \
echo synced_${dataset}_from_asa_to_spark' \
2>&1 | tee '$LOG_ROOT/$session.log'"
}

ensure_spark_continuation() {
    local session=m150_beir_materialize_spark_continuation
    if [ "$ENABLE_SPARK_CONTINUATION" != "1" ]; then
        return
    fi
    if local_tmux_has "$session"; then
        return
    fi
    if spark_done hotpotqa && spark_done msmarco && spark_done fever \
        && spark_done climate-fever; then
        return
    fi
    log "restart Spark continuation watcher"
    tmux new-session -d -s "$session" \
        "bash -lc 'set -euo pipefail; \
while ssh \"$SPARK_HOST\" tmux has-session -t bm25sae_m150_materialize_nq \
>/dev/null 2>&1; do \
date; echo waiting_spark_nq; sleep 300; done; \
cd \"$REPO_ROOT\"; \
DATASETS=\"hotpotqa msmarco webis-touche2020 dbpedia-entity fever climate-fever cqadupstack\" \
SKIP_PREPARE_IF_EXISTS=1 \
bash scripts/run_m150_beir_materialize_queue_local.sh' \
2>&1 | tee '$LOG_ROOT/$session.log'"
}

progress_snapshot() {
    {
        echo "--- local tmux ---"
        tmux ls 2>/dev/null | grep -E 'm150|bm25sae_m150' || true
        echo "--- spark tmux ---"
        ssh -o BatchMode=yes -o ConnectTimeout=8 "$SPARK_HOST" \
            "tmux ls 2>/dev/null | grep -E 'm150|bm25sae_m150' || true" \
            || true
        echo "--- homeai gpu ---"
        ssh -o BatchMode=yes -o ConnectTimeout=8 "$HOMEAI_HOST" \
            "nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
--format=csv,noheader 2>/dev/null || true" || true
        echo "--- asa gpu ---"
        ssh -o BatchMode=yes -o ConnectTimeout=8 "$ASA_HOST" \
            "nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
--format=csv,noheader 2>/dev/null || true" || true
        echo "--- artifacts ---"
        ssh -o BatchMode=yes -o ConnectTimeout=8 "$SPARK_HOST" \
            "for d in nq hotpotqa msmarco dbpedia-entity webis-touche2020 \
fever climate-fever cqadupstack; do \
d='$SPARK_ROOT'/\$d; f=\"\$d/documents.jsonl\"; \
done_marker=0; [ -f \"\$d/.materialized_done\" ] && done_marker=1; \
if [ -e \"\$f\" ]; then \
    bytes=\$(stat -c %s \"\$f\" 2>/dev/null || echo 0); \
    printf 'spark %s done=%s bytes=%s\n' \"\$d\" \"\$done_marker\" \"\$bytes\"; \
fi; done" \
            || true
        ssh -o BatchMode=yes -o ConnectTimeout=8 "$ASA_HOST" \
            "d='$ASA_ROOT'/fever; f=\"\$d/documents.jsonl\"; \
done_marker=0; [ -f \"\$d/.materialized_done\" ] && done_marker=1; \
if [ -e \"\$f\" ]; then \
    bytes=\$(stat -c %s \"\$f\" 2>/dev/null || echo 0); \
    printf 'asa fever done=%s bytes=%s\n' \"\$done_marker\" \"\$bytes\"; \
fi" \
            || true
    } >>"$LOG_PATH" 2>&1
}

check_errors() {
    local pattern='Traceback|CUDA out of memory|Killed|pull access denied|Error response'
    if find "$LOG_ROOT" -maxdepth 1 -name '*.log' ! -name 'm150_monitor.log' \
        -print0 \
        | xargs -0 tail -n 300 2>/dev/null \
        | grep -E "$pattern" >/dev/null 2>&1; then
        log "warning: recent M150 logs contain error markers; inspect $LOG_ROOT"
    fi
}

run_once() {
    if ! mkdir "$LOCK_DIR" >/dev/null 2>&1; then
        local lock_pid=''
        if [ -f "$LOCK_DIR/pid" ]; then
            lock_pid=$(cat "$LOCK_DIR/pid" 2>/dev/null || true)
        fi
        if [ -z "$lock_pid" ] || ! kill -0 "$lock_pid" >/dev/null 2>&1; then
            log "clear stale autopilot lock"
            rm -rf "$LOCK_DIR"
            if ! mkdir "$LOCK_DIR" >/dev/null 2>&1; then
                log "skip: another autopilot cycle is still running"
                return
            fi
        else
            log "skip: another autopilot cycle is still running"
            return
        fi
    fi
    printf '%s\n' "$$" >"$LOCK_DIR/pid"
    if [ "${BASH_VERSION%%.*}" -lt 4 ]; then
        # macOS bash 3 does not reliably trigger RETURN traps in all cases.
        # EXIT keeps the lock from surviving a killed tmux/session restart.
        trap 'rm -rf "$LOCK_DIR" >/dev/null 2>&1 || true' RETURN EXIT
    else
        trap 'rm -rf "$LOCK_DIR" >/dev/null 2>&1 || true' RETURN
    fi

    log "cycle start"
    ensure_spark_continuation
    start_next_local_mps
    start_xiaoni_webis
    ensure_local_sync_queue
    ensure_webis_sync
    ensure_dbpedia_homeai
    ensure_dbpedia_sync
    ensure_asa_fever_transfer
    ensure_asa_fever
    ensure_asa_fever_sync
    progress_snapshot
    check_errors
    log "cycle done"
}

if [ "$MODE" = "once" ]; then
    run_once
    exit 0
fi

while true; do
    run_once || true
    sleep "$INTERVAL_SECONDS"
done
