#!/usr/bin/env bash

set -euo pipefail

# Build M180B Stage-B rows with query-sharded distributed workers.
#
# This runner intentionally stops the old one-process M180B row builder. Large
# corpora such as msmarco must not be built by one Python process because SAE
# postings fanout becomes a single-core bottleneck. Each shard owns explicit
# query ids, writes complete rows, and the primary collector refuses to merge
# unless every selected query has exactly one validated row.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PRIMARY_HOST="${PRIMARY_HOST:-huoju@100.123.2.95}"
PRIMARY_SSH_OPTS="${PRIMARY_SSH_OPTS:-}"
SECONDARY_HOST="${SECONDARY_HOST:-huoju@100.79.155.97}"
PRIMARY_PUSH="${PRIMARY_PUSH:-huoju@100.123.2.95}"
HOSTS="${HOSTS:-spark1:$PRIMARY_HOST:0,2,4,6;spark2:$SECONDARY_HOST:1,3,5,7}"
if [ -z "${HOST_LABELS:-}" ]; then
    HOST_LABELS=""
    IFS=";" read -ra _host_specs_for_labels <<< "$HOSTS"
    for _host_spec in "${_host_specs_for_labels[@]}"; do
        [ -n "$_host_spec" ] || continue
        IFS=":" read -r _label _host _shards <<< "$_host_spec"
        if [ -z "$HOST_LABELS" ]; then
            HOST_LABELS="$_label"
        else
            HOST_LABELS+=",$_label"
        fi
    done
fi

REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
DATA_ROOT="${DATA_ROOT:-$REMOTE_ROOT/data}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-m180b-sharded-m150c6-v1}"
SESSION_PREFIX="${SESSION_PREFIX:-ii42_m180b_sharded_m150c6_v1}"
OLD_SESSION="${OLD_SESSION:-ii42_m180b_clean_m150c6_v1}"
OLD_CONTAINER="${OLD_CONTAINER:-ii42_m180b_clean_m150c6_v1}"
CLEAN_START="${CLEAN_START:-1}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
STAGE_A_RUN="${STAGE_A_RUN:-ii42-m180a-clean-stagea-v1}"
STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_latest.pt}"

SURFACE_ROOT="${SURFACE_ROOT:-$RUNS_ROOT/$RUN_NAME-surfaces}"
COLLECTED_ROOT="${COLLECTED_ROOT:-$RUNS_ROOT/$RUN_NAME-collected}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
PREFLIGHT_ROOT="${PREFLIGHT_ROOT:-$RUNS_ROOT/$RUN_NAME-preflight}"

NUM_SHARDS="${NUM_SHARDS:-8}"
MAX_PARALLEL_PER_HOST="${MAX_PARALLEL_PER_HOST:-2}"
QUERY_SELECTION_MODE="${QUERY_SELECTION_MODE:-random}"
QUERY_POOL_SIZE="${QUERY_POOL_SIZE:-0}"
SEED="${SEED:-1609}"

STREAM_TRAIN_SPECS="${STREAM_TRAIN_SPECS:-fiqa:train:0,nfcorpus:train:0,scifact:train:0,msmarco:train:6000:18000,hotpotqa:train:6000:18000,fever:train:6000:18000,dbpedia-entity:dev:6000:18000}"
STREAM_EVAL_SPECS="${STREAM_EVAL_SPECS:-fiqa:dev:0,nfcorpus:dev:0,quora:dev:1500:5000,msmarco:dev:1200:6000,hotpotqa:dev:1200:6000,fever:dev:1200:6000}"

CANDIDATE_K="${CANDIDATE_K:-192}"
DENSE_TOP_K="${DENSE_TOP_K:-500}"
BM25_TOP_K="${BM25_TOP_K:-500}"
SAE_TOP_K="${SAE_TOP_K:-500}"
SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-1024}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-32}"
SAE_DOC_BATCH_SIZE="${SAE_DOC_BATCH_SIZE:-1024}"
SAE_DOC_ACTIVE_K="${SAE_DOC_ACTIVE_K:-96}"
SAE_QUERY_ACTIVE_K="${SAE_QUERY_ACTIVE_K:-96}"
BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-0.30}"

BUILDER_TEACHER_DENSE_WEIGHT="${BUILDER_TEACHER_DENSE_WEIGHT:-0.80}"
BUILDER_TEACHER_FUSION_RANK_WEIGHT="${BUILDER_TEACHER_FUSION_RANK_WEIGHT:-0.75}"
BUILDER_TEACHER_BM25_RANK_WEIGHT="${BUILDER_TEACHER_BM25_RANK_WEIGHT:-0.05}"
BUILDER_ROW_WEIGHT_BM25_HIT="${BUILDER_ROW_WEIGHT_BM25_HIT:-0.45}"
BUILDER_ROW_WEIGHT_DENSE_HIT="${BUILDER_ROW_WEIGHT_DENSE_HIT:-4.0}"
BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="${BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE:-2.0}"
BUILDER_ROW_WEIGHT_RANK_REGRESSION="${BUILDER_ROW_WEIGHT_RANK_REGRESSION:-4.0}"
BUILDER_ROW_WEIGHT_SCORE_LOW="${BUILDER_ROW_WEIGHT_SCORE_LOW:-2.5}"
BUILDER_ROW_WEIGHT_NOT_RETRIEVED="${BUILDER_ROW_WEIGHT_NOT_RETRIEVED:-1.5}"
BUILDER_RANK_REGRESSION_ANCHOR_TOP_K="${BUILDER_RANK_REGRESSION_ANCHOR_TOP_K:-50}"
BUILDER_RANK_REGRESSION_MARGIN="${BUILDER_RANK_REGRESSION_MARGIN:-12}"

validate_run_paths() {
    if [[ "$RUN_NAME" != ii42-* ]]; then
        echo "refusing to clean unexpected RUN_NAME: $RUN_NAME" >&2
        exit 1
    fi
    for path in \
        "$SURFACE_ROOT" \
        "$COLLECTED_ROOT" \
        "$TRAIN_ROWS" \
        "$EVAL_ROWS" \
        "$PREFLIGHT_ROOT"
    do
        if [[ "$path" != "$RUNS_ROOT/$RUN_NAME"* ]]; then
            echo "refusing to clean path outside run root: $path" >&2
            exit 1
        fi
    done
}

ssh_cmd_for_label() {
    local label="$1"
    if [ "$label" = "spark1" ] && [ -n "$PRIMARY_SSH_OPTS" ]; then
        printf 'ssh %s' "$PRIMARY_SSH_OPTS"
    else
        printf 'ssh'
    fi
}

deploy_scripts() {
    local label="$1"
    local host="$2"
    local rsh=(ssh)
    if [ "$label" = "spark1" ] && [ -n "$PRIMARY_SSH_OPTS" ]; then
        read -r -a rsh <<< "ssh $PRIMARY_SSH_OPTS"
    fi
    rsync -az \
        -e "${rsh[*]}" \
        "$SCRIPT_DIR/research_sae_build_streaming_bm25_dense_sae_qrels_rows.py" \
        "$SCRIPT_DIR/research_sae_build_streaming_bm25_dense_qrels_rows.py" \
        "$SCRIPT_DIR/research_sae_build_streaming_dense_qrels_rows.py" \
        "$SCRIPT_DIR/research_sae_collect_sharded_stageb_rows.py" \
        "$SCRIPT_DIR/research_sae_common.py" \
        "$SCRIPT_DIR/research_sae_make_stageb_query_shards.py" \
        "$SCRIPT_DIR/research_sae_merge_candidate_rows.py" \
        "$SCRIPT_DIR/research_sae_m110_full_corpus_index_eval.py" \
        "$SCRIPT_DIR/research_sae_stageb_preflight.py" \
        "$host:$REPO_DIR/scripts/"
}

ensure_secondary_checkpoint() {
    if ssh "$SECONDARY_HOST" "test -s '$STAGE_A_CKPT'"; then
        return 0
    fi
    local tmp
    local primary_rsh=(ssh)
    if [ -n "$PRIMARY_SSH_OPTS" ]; then
        read -r -a primary_rsh <<< "ssh $PRIMARY_SSH_OPTS"
    fi
    tmp="$(mktemp -t ii42-m180a-ckpt.XXXXXX)"
    rsync -az -e "${primary_rsh[*]}" "$PRIMARY_HOST:$STAGE_A_CKPT" "$tmp"
    ssh "$SECONDARY_HOST" "mkdir -p '$(dirname "$STAGE_A_CKPT")'"
    rsync -az "$tmp" "$SECONDARY_HOST:$STAGE_A_CKPT.tmp"
    ssh "$SECONDARY_HOST" "mv '$STAGE_A_CKPT.tmp' '$STAGE_A_CKPT'"
    rm -f "$tmp"
}

clean_primary_run_state() {
    [ "$CLEAN_START" = "1" ] || return 0
    validate_run_paths
    local primary_ssh_cmd=(ssh)
    if [ -n "$PRIMARY_SSH_OPTS" ]; then
        read -r -a primary_ssh_cmd <<< "ssh $PRIMARY_SSH_OPTS"
    fi
    "${primary_ssh_cmd[@]}" "$PRIMARY_HOST" \
        RUN_NAME="$RUN_NAME" \
        SESSION_PREFIX="$SESSION_PREFIX" \
        OLD_SESSION="$OLD_SESSION" \
        OLD_CONTAINER="$OLD_CONTAINER" \
        SURFACE_ROOT="$SURFACE_ROOT" \
        COLLECTED_ROOT="$COLLECTED_ROOT" \
        TRAIN_ROWS="$TRAIN_ROWS" \
        EVAL_ROWS="$EVAL_ROWS" \
        PREFLIGHT_ROOT="$PREFLIGHT_ROOT" \
        RUNS_ROOT="$RUNS_ROOT" \
        bash -s <<'REMOTE'
set -euo pipefail
tmux kill-session -t "${SESSION_PREFIX}_collector" >/dev/null 2>&1 || true
tmux kill-session -t "$OLD_SESSION" >/dev/null 2>&1 || true
docker rm -f "$OLD_CONTAINER" >/dev/null 2>&1 || true
for container in $(docker ps -aq --filter "name=$SESSION_PREFIX" 2>/dev/null); do
    docker rm -f "$container" >/dev/null 2>&1 || true
done
rm -rf \
    "$SURFACE_ROOT" \
    "$COLLECTED_ROOT" \
    "$TRAIN_ROWS" \
    "$EVAL_ROWS" \
    "$PREFLIGHT_ROOT" \
    "$RUNS_ROOT/$RUN_NAME-rows-ready"
mkdir -p "$SURFACE_ROOT"
REMOTE
}

clean_worker_surface() {
    [ "$CLEAN_START" = "1" ] || return 0
    local label="$1"
    local host="$2"
    local ssh_cmd
    ssh_cmd="$(ssh_cmd_for_label "$label")"
    read -r -a ssh_cmd_array <<< "$ssh_cmd"
    "${ssh_cmd_array[@]}" "$host" \
        LABEL="$label" \
        SESSION_PREFIX="$SESSION_PREFIX" \
        SURFACE_ROOT="$SURFACE_ROOT" \
        bash -s <<'REMOTE'
set -euo pipefail
tmux kill-session -t "${SESSION_PREFIX}_${LABEL}" >/dev/null 2>&1 || true
for container in $(docker ps -aq --filter "name=${SESSION_PREFIX}_${LABEL}" 2>/dev/null); do
    docker rm -f "$container" >/dev/null 2>&1 || true
done
rm -rf "$SURFACE_ROOT"
mkdir -p "$SURFACE_ROOT"
REMOTE
}

start_worker() {
    local label="$1"
    local host="$2"
    local shards="$3"
    local session="${SESSION_PREFIX}_${label}"
    local log="$LOG_ROOT/${session}.log"
    local job_dir="$RUNS_ROOT/$RUN_NAME-job"
    local worker_script="$job_dir/worker_${label}.sh"

    local ssh_cmd=(ssh)
    if [ "$label" = "spark1" ] && [ -n "$PRIMARY_SSH_OPTS" ]; then
        read -r -a ssh_cmd <<< "ssh $PRIMARY_SSH_OPTS"
    fi
    "${ssh_cmd[@]}" "$host" \
        LABEL="$label" \
        SHARDS="$shards" \
        REMOTE_ROOT="$REMOTE_ROOT" \
        REPO_DIR="$REPO_DIR" \
        DIFFSAE_DIR="$DIFFSAE_DIR" \
        RUNS_ROOT="$RUNS_ROOT" \
        LOG_ROOT="$LOG_ROOT" \
        IMAGE="$IMAGE" \
        RUN_NAME="$RUN_NAME" \
        SESSION="$session" \
        LOG="$log" \
        BEIR_ROOT="$BEIR_ROOT" \
        MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \
        STAGE_A_CKPT="$STAGE_A_CKPT" \
        SURFACE_ROOT="$SURFACE_ROOT" \
        NUM_SHARDS="$NUM_SHARDS" \
        MAX_PARALLEL_PER_HOST="$MAX_PARALLEL_PER_HOST" \
        QUERY_SELECTION_MODE="$QUERY_SELECTION_MODE" \
        QUERY_POOL_SIZE="$QUERY_POOL_SIZE" \
        SEED="$SEED" \
        STREAM_TRAIN_SPECS="$STREAM_TRAIN_SPECS" \
        STREAM_EVAL_SPECS="$STREAM_EVAL_SPECS" \
        CANDIDATE_K="$CANDIDATE_K" \
        DENSE_TOP_K="$DENSE_TOP_K" \
        BM25_TOP_K="$BM25_TOP_K" \
        SAE_TOP_K="$SAE_TOP_K" \
        SOURCE_TOP_K="$SOURCE_TOP_K" \
        DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
        QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
        SAE_DOC_BATCH_SIZE="$SAE_DOC_BATCH_SIZE" \
        SAE_DOC_ACTIVE_K="$SAE_DOC_ACTIVE_K" \
        SAE_QUERY_ACTIVE_K="$SAE_QUERY_ACTIVE_K" \
        BM25_MAX_DF_RATIO="$BM25_MAX_DF_RATIO" \
        BUILDER_TEACHER_DENSE_WEIGHT="$BUILDER_TEACHER_DENSE_WEIGHT" \
        BUILDER_TEACHER_FUSION_RANK_WEIGHT="$BUILDER_TEACHER_FUSION_RANK_WEIGHT" \
        BUILDER_TEACHER_BM25_RANK_WEIGHT="$BUILDER_TEACHER_BM25_RANK_WEIGHT" \
        BUILDER_ROW_WEIGHT_BM25_HIT="$BUILDER_ROW_WEIGHT_BM25_HIT" \
        BUILDER_ROW_WEIGHT_DENSE_HIT="$BUILDER_ROW_WEIGHT_DENSE_HIT" \
        BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE" \
        BUILDER_ROW_WEIGHT_RANK_REGRESSION="$BUILDER_ROW_WEIGHT_RANK_REGRESSION" \
        BUILDER_ROW_WEIGHT_SCORE_LOW="$BUILDER_ROW_WEIGHT_SCORE_LOW" \
        BUILDER_ROW_WEIGHT_NOT_RETRIEVED="$BUILDER_ROW_WEIGHT_NOT_RETRIEVED" \
        BUILDER_RANK_REGRESSION_ANCHOR_TOP_K="$BUILDER_RANK_REGRESSION_ANCHOR_TOP_K" \
        BUILDER_RANK_REGRESSION_MARGIN="$BUILDER_RANK_REGRESSION_MARGIN" \
        PRIMARY_PUSH="$PRIMARY_PUSH" \
        bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$LOG_ROOT" "$RUNS_ROOT/$RUN_NAME-job"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true

write_env_header() {
    local path="$1"
    shift
    {
        echo '#!/usr/bin/env bash'
        echo 'set -euo pipefail'
        for name in "$@"; do
            printf 'export %s=%q\n' "$name" "${!name}"
        done
    } > "$path"
}

write_env_header "$RUNS_ROOT/$RUN_NAME-job/worker_${LABEL}.sh" \
    LABEL SHARDS REMOTE_ROOT REPO_DIR DIFFSAE_DIR RUNS_ROOT LOG_ROOT IMAGE \
    RUN_NAME SESSION BEIR_ROOT MATERIALIZED_ROOT STAGE_A_CKPT SURFACE_ROOT \
    NUM_SHARDS MAX_PARALLEL_PER_HOST QUERY_SELECTION_MODE QUERY_POOL_SIZE \
    SEED STREAM_TRAIN_SPECS STREAM_EVAL_SPECS CANDIDATE_K DENSE_TOP_K \
    BM25_TOP_K SAE_TOP_K SOURCE_TOP_K DOC_BATCH_SIZE QUERY_BATCH_SIZE \
    SAE_DOC_BATCH_SIZE SAE_DOC_ACTIVE_K SAE_QUERY_ACTIVE_K \
    BM25_MAX_DF_RATIO BUILDER_TEACHER_DENSE_WEIGHT \
    BUILDER_TEACHER_FUSION_RANK_WEIGHT BUILDER_TEACHER_BM25_RANK_WEIGHT \
    BUILDER_ROW_WEIGHT_BM25_HIT BUILDER_ROW_WEIGHT_DENSE_HIT \
    BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE BUILDER_ROW_WEIGHT_RANK_REGRESSION \
    BUILDER_ROW_WEIGHT_SCORE_LOW BUILDER_ROW_WEIGHT_NOT_RETRIEVED \
    BUILDER_RANK_REGRESSION_ANCHOR_TOP_K BUILDER_RANK_REGRESSION_MARGIN \
    PRIMARY_PUSH

cat >> "$RUNS_ROOT/$RUN_NAME-job/worker_${LABEL}.sh" <<'WORKER'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/workspace/scripts:/diffsae-codex/src

split_specs() {
    local specs="$1"
    local split_name="$2"
    IFS="," read -ra items <<< "$specs"
    for item in "${items[@]}"; do
        [ -n "$item" ] || continue
        IFS=":" read -r dataset qrel_split max_queries spec_pool <<< "$item"
        local query_pool="$QUERY_POOL_SIZE"
        if [ -n "${spec_pool:-}" ]; then
            query_pool="$spec_pool"
        fi
        local safe="${dataset}_${qrel_split}_max${max_queries}_pool${query_pool}"
        local query_root="$SURFACE_ROOT/$split_name/$safe/query_shards"
        mkdir -p "$query_root"
        python3 "$REPO_DIR/scripts/research_sae_make_stageb_query_shards.py" \
            --beir-root "$BEIR_ROOT" \
            --dataset "$dataset" \
            --qrel-split "$qrel_split" \
            --output-root "$query_root" \
            --num-shards "$NUM_SHARDS" \
            --max-queries "$max_queries" \
            --query-pool-size "$query_pool" \
            --query-selection-mode "$QUERY_SELECTION_MODE" \
            --seed "$SEED"
    done
}

run_one_shard() {
    local split_name="$1"
    local item="$2"
    local shard_index="$3"
    IFS=":" read -r dataset qrel_split max_queries spec_pool <<< "$item"
    local query_pool="$QUERY_POOL_SIZE"
    if [ -n "${spec_pool:-}" ]; then
        query_pool="$spec_pool"
    fi
    local safe="${dataset}_${qrel_split}_max${max_queries}_pool${query_pool}"
    local shard_name
    shard_name=$(printf 'shard-%03d' "$shard_index")
    local query_root="$SURFACE_ROOT/$split_name/$safe/query_shards"
    local out_root="$SURFACE_ROOT/$split_name/$safe/shard_outputs/$shard_name"
    local query_ids="$query_root/$shard_name/query_ids.txt"
    if [ ! -s "$query_ids" ]; then
        echo "missing query shard file: $query_ids" >&2
        exit 1
    fi
    if [ -f "$out_root/candidate_rows.jsonl" ]; then
        echo "reuse $split_name $safe $shard_name"
        return
    fi
    rm -rf "$out_root"
    mkdir -p "$out_root"
    cp "$query_ids" "$out_root/query_ids.txt"
    local container="${SESSION}_${split_name}_${safe}_${shard_name}"
    docker rm -f "$container" >/dev/null 2>&1 || true
    docker run --rm \
        --name "$container" \
        --gpus all \
        --ipc=host \
        --shm-size 8g \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -v "$REPO_DIR:/workspace" \
        -v "$DIFFSAE_DIR:/diffsae-codex" \
        -v "$REMOTE_ROOT:$REMOTE_ROOT" \
        -w /workspace \
        "$IMAGE" \
        bash -lc "
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
python3 scripts/research_sae_build_streaming_bm25_dense_sae_qrels_rows.py \
    --beir-root '$BEIR_ROOT' \
    --materialized-root '$MATERIALIZED_ROOT' \
    --dataset '$dataset' \
    --qrel-split '$qrel_split' \
    --output-root '$out_root' \
    --bm25-use-embedded-documents \
    --selected-query-ids '$query_ids' \
    --candidate-k '$CANDIDATE_K' \
    --dense-top-k '$DENSE_TOP_K' \
    --bm25-top-k '$BM25_TOP_K' \
    --sae-top-k '$SAE_TOP_K' \
    --source-top-k '$SOURCE_TOP_K' \
    --doc-batch-size '$DOC_BATCH_SIZE' \
    --query-batch-size '$QUERY_BATCH_SIZE' \
    --sae-doc-batch-size '$SAE_DOC_BATCH_SIZE' \
    --sae-doc-active-k '$SAE_DOC_ACTIVE_K' \
    --sae-query-active-k '$SAE_QUERY_ACTIVE_K' \
    --device cuda \
    --split '$split_name' \
    --source-family '$RUN_NAME:$dataset:$qrel_split:$shard_name' \
    --query-selection-mode '$QUERY_SELECTION_MODE' \
    --query-pool-size 0 \
    --bm25-max-df-ratio '$BM25_MAX_DF_RATIO' \
    --teacher-dense-weight '$BUILDER_TEACHER_DENSE_WEIGHT' \
    --teacher-fusion-rank-weight '$BUILDER_TEACHER_FUSION_RANK_WEIGHT' \
    --teacher-bm25-rank-weight '$BUILDER_TEACHER_BM25_RANK_WEIGHT' \
    --row-weight-bm25-hit '$BUILDER_ROW_WEIGHT_BM25_HIT' \
    --row-weight-dense-hit '$BUILDER_ROW_WEIGHT_DENSE_HIT' \
    --row-weight-bm25-false-positive \
        '$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE' \
    --row-weight-rank-regression '$BUILDER_ROW_WEIGHT_RANK_REGRESSION' \
    --row-weight-score-low '$BUILDER_ROW_WEIGHT_SCORE_LOW' \
    --row-weight-not-retrieved '$BUILDER_ROW_WEIGHT_NOT_RETRIEVED' \
    --rank-regression-anchor-top-k \
        '$BUILDER_RANK_REGRESSION_ANCHOR_TOP_K' \
    --rank-regression-margin '$BUILDER_RANK_REGRESSION_MARGIN' \
    --sae-checkpoint '$STAGE_A_CKPT' \
    --expected-dim 1024 \
    --expected-features 16384 \
    --row-weight-sae-lost '$BUILDER_ROW_WEIGHT_DENSE_HIT' \
    --row-weight-bm25-lost '$BUILDER_ROW_WEIGHT_SCORE_LOW' \
    --row-weight-dense-gap '$BUILDER_ROW_WEIGHT_DENSE_HIT'
"
}

run_assigned() {
    local specs="$1"
    local split_name="$2"
    IFS="," read -ra items <<< "$specs"
    IFS="," read -ra shard_items <<< "$SHARDS"
    local running=0
    for item in "${items[@]}"; do
        [ -n "$item" ] || continue
        for shard_index in "${shard_items[@]}"; do
            echo "== $(date -Is) start $split_name $item shard-$shard_index =="
            run_one_shard "$split_name" "$item" "$shard_index" &
            running=$((running + 1))
            if [ "$running" -ge "$MAX_PARALLEL_PER_HOST" ]; then
                wait -n
                running=$((running - 1))
            fi
        done
    done
    wait
}

split_specs "$STREAM_TRAIN_SPECS" train
split_specs "$STREAM_EVAL_SPECS" validation
run_assigned "$STREAM_TRAIN_SPECS" train
run_assigned "$STREAM_EVAL_SPECS" validation

if [ "$LABEL" != "spark1" ]; then
    rsync -az -e "ssh -o StrictHostKeyChecking=accept-new" \
        "$SURFACE_ROOT/" "$PRIMARY_PUSH:$SURFACE_ROOT/"
fi
touch "$SURFACE_ROOT/host_done_$LABEL"
if [ "$LABEL" != "spark1" ]; then
    ssh -o StrictHostKeyChecking=accept-new "$PRIMARY_PUSH" \
        "mkdir -p '$SURFACE_ROOT' && touch '$SURFACE_ROOT/host_done_$LABEL'"
fi
echo "worker $LABEL done"
WORKER

chmod +x "$RUNS_ROOT/$RUN_NAME-job/worker_${LABEL}.sh"
tmux new-session -d -s "$SESSION" \
    "bash '$RUNS_ROOT/$RUN_NAME-job/worker_${LABEL}.sh' 2>&1 | tee '$LOG'"
echo "started worker $LABEL session=$SESSION log=$LOG"
REMOTE
}

start_collector() {
    local session="${SESSION_PREFIX}_collector"
    local log="$LOG_ROOT/${session}.log"
    local ssh_cmd=(ssh)
    if [ -n "$PRIMARY_SSH_OPTS" ]; then
        read -r -a ssh_cmd <<< "ssh $PRIMARY_SSH_OPTS"
    fi
    "${ssh_cmd[@]}" "$PRIMARY_HOST" \
        REMOTE_ROOT="$REMOTE_ROOT" \
        REPO_DIR="$REPO_DIR" \
        RUNS_ROOT="$RUNS_ROOT" \
        LOG_ROOT="$LOG_ROOT" \
        RUN_NAME="$RUN_NAME" \
        SESSION="$session" \
        LOG="$log" \
        BEIR_ROOT="$BEIR_ROOT" \
        MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \
        STAGE_A_CKPT="$STAGE_A_CKPT" \
        SURFACE_ROOT="$SURFACE_ROOT" \
        COLLECTED_ROOT="$COLLECTED_ROOT" \
        TRAIN_ROWS="$TRAIN_ROWS" \
        EVAL_ROWS="$EVAL_ROWS" \
        PREFLIGHT_ROOT="$PREFLIGHT_ROOT" \
        STREAM_TRAIN_SPECS="$STREAM_TRAIN_SPECS" \
        STREAM_EVAL_SPECS="$STREAM_EVAL_SPECS" \
        CANDIDATE_K="$CANDIDATE_K" \
        SEED="$SEED" \
        HOST_LABELS="$HOST_LABELS" \
        bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$LOG_ROOT" "$RUNS_ROOT/$RUN_NAME-job"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true

write_env_header() {
    local path="$1"
    shift
    {
        echo '#!/usr/bin/env bash'
        echo 'set -euo pipefail'
        for name in "$@"; do
            printf 'export %s=%q\n' "$name" "${!name}"
        done
    } > "$path"
}

write_env_header "$RUNS_ROOT/$RUN_NAME-job/collector.sh" \
    REMOTE_ROOT REPO_DIR RUNS_ROOT LOG_ROOT RUN_NAME SESSION BEIR_ROOT \
    MATERIALIZED_ROOT STAGE_A_CKPT SURFACE_ROOT COLLECTED_ROOT TRAIN_ROWS \
    EVAL_ROWS PREFLIGHT_ROOT STREAM_TRAIN_SPECS STREAM_EVAL_SPECS \
    CANDIDATE_K SEED HOST_LABELS

cat >> "$RUNS_ROOT/$RUN_NAME-job/collector.sh" <<'COLLECTOR'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$REPO_DIR/scripts:${PYTHONPATH:-}"

IFS="," read -ra labels <<< "$HOST_LABELS"
for label in "${labels[@]}"; do
    marker="$SURFACE_ROOT/host_done_$label"
    echo "waiting for $marker"
    until [ -f "$marker" ]; do
        sleep 60
    done
done

collect_specs() {
    local specs="$1"
    local split_name="$2"
    local final_root="$3"
    local collected_args=()
    IFS="," read -ra items <<< "$specs"
    for item in "${items[@]}"; do
        [ -n "$item" ] || continue
        IFS=":" read -r dataset qrel_split max_queries spec_pool <<< "$item"
        local query_pool="${spec_pool:-0}"
        local safe="${dataset}_${qrel_split}_max${max_queries}_pool${query_pool}"
        local root="$SURFACE_ROOT/$split_name/$safe"
        local out="$COLLECTED_ROOT/$split_name/$safe"
        python3 "$REPO_DIR/scripts/research_sae_collect_sharded_stageb_rows.py" \
            --shard-root "$root/shard_outputs" \
            --manifest "$root/query_shards/query_shard_manifest.json" \
            --output-root "$out" \
            --source-prefix "$RUN_NAME:$split_name:$dataset:$qrel_split" \
            --split "$split_name" \
            --candidate-k "$CANDIDATE_K" \
            --max-rows "$max_queries" \
            --seed "$SEED" \
            --require-bm25-scores \
            --require-sae-source
        collected_args+=(--input-root "$out")
    done
    python3 "$REPO_DIR/scripts/research_sae_merge_candidate_rows.py" \
        "${collected_args[@]}" \
        --output-root "$final_root" \
        --corpus-root "$COLLECTED_ROOT/unused" \
        --source-prefix "$RUN_NAME:$split_name" \
        --split "$split_name" \
        --write-filtered-corpus
}

rm -rf "$COLLECTED_ROOT" "$TRAIN_ROWS" "$EVAL_ROWS"
mkdir -p "$COLLECTED_ROOT"
collect_specs "$STREAM_TRAIN_SPECS" train "$TRAIN_ROWS"
collect_specs "$STREAM_EVAL_SPECS" validation "$EVAL_ROWS"

mkdir -p "$PREFLIGHT_ROOT"
python3 "$REPO_DIR/scripts/research_sae_stageb_preflight.py" \
    --checkpoint "$STAGE_A_CKPT" \
    --materialized-root "$MATERIALIZED_ROOT" \
    --beir-root "$BEIR_ROOT" \
    --expected-dim 1024 \
    --expected-features 16384 \
    --candidate-k "$CANDIDATE_K" \
    --candidate-root "$TRAIN_ROWS" \
    --candidate-root "$EVAL_ROWS" \
    --require-bm25-scores \
    --require-sae-source \
    --output "$PREFLIGHT_ROOT/sharded_post_merge.json"

touch "$RUNS_ROOT/$RUN_NAME-rows-ready"
echo "rows ready: $TRAIN_ROWS $EVAL_ROWS"
COLLECTOR

chmod +x "$RUNS_ROOT/$RUN_NAME-job/collector.sh"
tmux new-session -d -s "$SESSION" \
    "bash '$RUNS_ROOT/$RUN_NAME-job/collector.sh' 2>&1 | tee '$LOG'"
echo "started collector session=$SESSION log=$LOG"
REMOTE
}

echo "deploying scripts"
IFS=";" read -ra host_specs <<< "$HOSTS"
needs_secondary=0
for host_spec in "${host_specs[@]}"; do
    [ -n "$host_spec" ] || continue
    IFS=":" read -r label host shards <<< "$host_spec"
    deploy_scripts "$label" "$host"
    if [ "$label" != "spark1" ]; then
        needs_secondary=1
    fi
done
if [ "$needs_secondary" = "1" ]; then
    ensure_secondary_checkpoint
fi

if [ "$CLEAN_START" = "1" ]; then
    echo "cleaning previous run state"
    clean_primary_run_state
    for host_spec in "${host_specs[@]}"; do
        [ -n "$host_spec" ] || continue
        IFS=":" read -r label host shards <<< "$host_spec"
        clean_worker_surface "$label" "$host"
    done
fi

echo "stopping old single-process job on primary"
primary_ssh_cmd=(ssh)
if [ -n "$PRIMARY_SSH_OPTS" ]; then
    read -r -a primary_ssh_cmd <<< "ssh $PRIMARY_SSH_OPTS"
fi
"${primary_ssh_cmd[@]}" "$PRIMARY_HOST" "tmux kill-session -t '$OLD_SESSION' >/dev/null 2>&1 || true; docker rm -f '$OLD_CONTAINER' >/dev/null 2>&1 || true"

for host_spec in "${host_specs[@]}"; do
    [ -n "$host_spec" ] || continue
    IFS=":" read -r label host shards <<< "$host_spec"
    start_worker "$label" "$host" "$shards"
done
start_collector

echo "started sharded rows run: $RUN_NAME"
echo "primary surface: $PRIMARY_HOST:$SURFACE_ROOT"
echo "ready marker: $PRIMARY_HOST:$RUNS_ROOT/$RUN_NAME-rows-ready"
