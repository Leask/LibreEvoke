#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_HOST="${REMOTE_HOST:-spark-2}"
M1960_ROOT="${M1960_ROOT:-/home/huoju/leask/runs/ii42-m1960-historical-selftrain-replay-v1}"
M1963_ROOT="${M1963_ROOT:-/home/huoju/leask/runs/ii42-m1963-m190-bmp-full15-v1}"
LOCAL_M1960_ROOT="${LOCAL_M1960_ROOT:-/Volumes/Betty/II42/m1960-historical-selftrain-replay-v1}"
STAGING_ROOT="${STAGING_ROOT:-/Volumes/Betty/Tmp/ii42-beir15-pg-staging/msmarco}"
TRANSFER_ROOT="${TRANSFER_ROOT:-${LOCAL_M1960_ROOT}/transfer}"
PARTS_ROOT="${PARTS_ROOT:-${TRANSFER_ROOT}/msmarco-zst-parts}"
REMOTE_RECOVERED="${M1960_ROOT}/recovered/msmarco"
REMOTE_PARTS="${REMOTE_RECOVERED}/transfer-parts"
REMOTE_ARCHIVE="${REMOTE_RECOVERED}/msmarco.documents.m150-pplx.jsonl.zst"
LOCAL_ARCHIVE="${TRANSFER_ROOT}/msmarco.documents.m150-pplx.jsonl.zst"
LOCAL_VALIDATION="${LOCAL_M1960_ROOT}/provenance/msmarco_historical_embedding_validation.json"
PIPELINE_LOG="${PIPELINE_LOG:-${LOCAL_M1960_ROOT}/logs/msmarco-recovery-pipeline.log}"
SSH_BIN="${SSH_BIN:-ssh}"
RSYNC_BIN="${RSYNC_BIN:-rsync}"
TRANSFER_ATTEMPTS="${TRANSFER_ATTEMPTS:-12}"
TRANSFER_RETRY_SECONDS="${TRANSFER_RETRY_SECONDS:-10}"

DOCUMENT_SHA256="fa6e515b03add6cff23d3e4f19c91b7061f5b805dfeefaabbad94057dca9c4ba"
ARCHIVE_SHA256="b32dec2140ebc165177696f80ce85e8503070a04f49d6383896322eb62e30d7b"
QUERY_SHA256="b95b63fe5824909712ce6aa8d3417849db5cd2d714a41200d25eb8290b030555"
QRELS_SHA256="f1d6165470bf61df7f0aecc6664bfc521509aa61edf42079b8cbfebf46279512"
QUERY_ID_DIGEST="ac460c58cd20175c656beb801d67729baa9ca72faf65ad02707b3bd70d87ffac"

ssh_options=(
    -o BatchMode=yes
    -o ControlMaster=no
    -o ControlPath=none
    -o ServerAliveInterval=60
    -o ServerAliveCountMax=5
    -T
)
rsync_rsh='ssh -o BatchMode=yes -o ControlMaster=no -o ControlPath=none'
rsync_rsh+=' -o ServerAliveInterval=60 -o ServerAliveCountMax=5'

log() {
    printf '[m1960-recovery] %s\n' "$*"
}

remote() {
    "${SSH_BIN}" "${ssh_options[@]}" "${REMOTE_HOST}" "$@"
}

transfer_part() {
    local part="$1"
    local attempt
    for ((attempt = 1; attempt <= TRANSFER_ATTEMPTS; attempt += 1)); do
        if "${RSYNC_BIN}" -a --partial --append-verify -e "${rsync_rsh}" \
            "${part}" "${REMOTE_HOST}:${REMOTE_PARTS}/"
        then
            return 0
        fi
        log "transfer retry part=$(basename "${part}") attempt=${attempt}"
        sleep "${TRANSFER_RETRY_SECONDS}"
    done
    return 1
}

for path in \
    "${LOCAL_ARCHIVE}" \
    "${LOCAL_ARCHIVE}.sha256" \
    "${PARTS_ROOT}/SHA256SUMS" \
    "${LOCAL_VALIDATION}" \
    "${STAGING_ROOT}/queries.jsonl" \
    "${STAGING_ROOT}/quality_qrels.json" \
    "${STAGING_ROOT}/official_prepare_summary.json"
do
    if [[ ! -s "${path}" ]]; then
        printf 'missing M1960 recovery input: %s\n' "${path}" >&2
        exit 66
    fi
done

parts=("${PARTS_ROOT}"/msmarco.zst.*.part)
if [[ "${#parts[@]}" -ne 15 ]]; then
    printf 'expected 15 MSMARCO transfer parts, found %s\n' \
        "${#parts[@]}" >&2
    exit 65
fi

mkdir -p "$(dirname "${PIPELINE_LOG}")"
exec > >(tee -a "${PIPELINE_LOG}") 2>&1

log 'validating local compressed archive and part manifest'
(
    cd "${TRANSFER_ROOT}"
    shasum -a 256 -c "$(basename "${LOCAL_ARCHIVE}.sha256")"
)
(
    cd "${PARTS_ROOT}"
    shasum -a 256 -c SHA256SUMS
)

log 'creating isolated remote recovery directories'
remote mkdir -p \
    "${REMOTE_RECOVERED}" \
    "${REMOTE_PARTS}" \
    "${M1960_ROOT}/logs" \
    "${M1960_ROOT}/provenance" \
    "${M1960_ROOT}/source/scripts"

log 'syncing recovery code and small identity-bound inputs'
"${RSYNC_BIN}" -a --checksum -e "${rsync_rsh}" \
    "${REPO_ROOT}/scripts/verify_m1960_historical_embedding_artifact.py" \
    "${REPO_ROOT}/scripts/run_m1960_msmarco_recovered_export_spark.sh" \
    "${REPO_ROOT}/scripts/export_m1960_m190_checkpoint_surface.py" \
    "${REPO_ROOT}/scripts/verify_m1960_surface_manifest.py" \
    "${REPO_ROOT}/scripts/research_sae_m110_full_corpus_index_eval.py" \
    "${REPO_ROOT}/scripts/research_sae_common.py" \
    "${REMOTE_HOST}:${M1960_ROOT}/source/scripts/"
"${RSYNC_BIN}" -a --checksum -e "${rsync_rsh}" \
    "${STAGING_ROOT}/queries.jsonl" \
    "${STAGING_ROOT}/quality_qrels.json" \
    "${STAGING_ROOT}/official_prepare_summary.json" \
    "${REMOTE_HOST}:${REMOTE_RECOVERED}/"
"${RSYNC_BIN}" -a --checksum -e "${rsync_rsh}" \
    "${LOCAL_VALIDATION}" \
    "${REMOTE_HOST}:${M1960_ROOT}/provenance/"
"${RSYNC_BIN}" -a --checksum -e "${rsync_rsh}" \
    "${PARTS_ROOT}/SHA256SUMS" \
    "${REMOTE_HOST}:${REMOTE_PARTS}/"

log 'transferring 15 checksum-bound parts in parallel'
transfer_pids=()
for part in "${parts[@]}"; do
    transfer_part "${part}" &
    transfer_pids+=("$!")
done
transfer_failed=0
for pid in "${transfer_pids[@]}"; do
    if ! wait "${pid}"; then
        transfer_failed=1
    fi
done
if [[ "${transfer_failed}" -ne 0 ]]; then
    printf 'one or more MSMARCO transfer streams failed\n' >&2
    exit 74
fi

log 'verifying parts, assembling archive, and decompressing atomically'
remote bash -s -- \
    "${REMOTE_PARTS}" \
    "${REMOTE_ARCHIVE}" \
    "${ARCHIVE_SHA256}" \
    "${REMOTE_RECOVERED}/documents.jsonl" <<'REMOTE_ASSEMBLE'
set -euo pipefail
parts_root="$1"
archive="$2"
archive_sha256="$3"
documents="$4"
cd "${parts_root}"
sha256sum -c SHA256SUMS
cat msmarco.zst.*.part > "${archive}.assembled"
printf '%s  %s\n' "${archive_sha256}" "${archive}.assembled" \
    | sha256sum -c -
mv -f "${archive}.assembled" "${archive}"
rm -f "${documents}.partial"
zstd -d -T0 -f "${archive}" -o "${documents}.partial"
mv -f "${documents}.partial" "${documents}"
REMOTE_ASSEMBLE

log 'recomputing the complete historical-artifact gate on spark-2'
remote python3 \
    "${M1960_ROOT}/source/scripts/verify_m1960_historical_embedding_artifact.py" \
    --documents "${REMOTE_RECOVERED}/documents.jsonl" \
    --queries "${REMOTE_RECOVERED}/queries.jsonl" \
    --qrels "${REMOTE_RECOVERED}/quality_qrels.json" \
    --prepare-summary "${REMOTE_RECOVERED}/official_prepare_summary.json" \
    --output-json \
    "${M1960_ROOT}/provenance/msmarco_recovered_remote_validation.json" \
    --dataset msmarco \
    --expected-document-rows 8841823 \
    --expected-document-size 66063233827 \
    --expected-documents-sha256 "${DOCUMENT_SHA256}" \
    --expected-query-rows 43 \
    --expected-qrel-pairs 4102 \
    --expected-query-id-digest "${QUERY_ID_DIGEST}" \
    --expected-queries-sha256 "${QUERY_SHA256}" \
    --expected-qrels-sha256 "${QRELS_SHA256}" \
    --embedding-dim 1024 \
    --sample-every 100000 \
    --progress-every 1000000

log 'recovered artifact passed; stopping only the superseded fallback job'
remote bash -s <<'REMOTE_STOP'
set -euo pipefail
tmux kill-session -t ii42_m1963_msmarco_handoff 2>/dev/null || true
mapfile -t containers < <(
    docker ps --filter ancestor=ii42-m1960-pplx:26.03 \
        --format '{{.ID}}'
)
if (( ${#containers[@]} > 1 )); then
    printf 'refusing to stop %s candidate rematerialization containers\n' \
        "${#containers[@]}" >&2
    exit 70
fi
if (( ${#containers[@]} == 1 )); then
    docker stop --time 30 "${containers[0]}"
fi
tmux kill-session -t ii42_m1960_msmarco_rematerialize \
    2>/dev/null || true
REMOTE_STOP

log 'starting recovered M190 export'
export_pid="$(remote bash -s -- "${M1960_ROOT}" <<'REMOTE_EXPORT'
set -euo pipefail
root="$1"
session=ii42_m1960_msmarco_recovered_export
if tmux has-session -t "${session}" 2>/dev/null; then
    printf 'recovered export session already exists\n' >&2
    exit 73
fi
tmux new-session -d -s "${session}" \
    "cd '${root}/source' && exec bash scripts/run_m1960_msmarco_recovered_export_spark.sh > '${root}/logs/msmarco_recovered_export.log' 2>&1"
sleep 1
tmux list-panes -t "${session}" -F '#{pane_pid}'
REMOTE_EXPORT
)"
if [[ ! "${export_pid}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'invalid recovered export pid: %s\n' "${export_pid}" >&2
    exit 70
fi

log "starting exact-BMP handoff after export pid=${export_pid}"
handoff_pid="$(remote bash -s -- \
    "${M1963_ROOT}" "${export_pid}" <<'REMOTE_HANDOFF'
set -euo pipefail
root="$1"
wait_pid="$2"
session=ii42_m1963_msmarco_handoff
if tmux has-session -t "${session}" 2>/dev/null; then
    printf 'MSMARCO handoff session already exists\n' >&2
    exit 73
fi
tmux new-session -d -s "${session}" \
    "cd '${root}/source' && WAIT_PID='${wait_pid}' exec bash run_m1963_msmarco_handoff_spark.sh > '${root}/logs/msmarco-handoff.log' 2>&1"
sleep 1
tmux list-panes -t "${session}" -F '#{pane_pid}'
REMOTE_HANDOFF
)"
if [[ ! "${handoff_pid}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'invalid exact-BMP handoff pid: %s\n' "${handoff_pid}" >&2
    exit 70
fi

log "waiting for exact-BMP handoff pid=${handoff_pid} and finalizing full15"
WAIT_PID="${handoff_pid}" \
    bash "${REPO_ROOT}/scripts/run_m1963_msmarco_finalize_local.sh"
log 'M1960/M1963 MSMARCO recovery pipeline complete'
