#!/usr/bin/env bash

set -euo pipefail

# Build M180B Stage-B rows from indexed full-corpus rankings.
#
# The old scanner rebuilt BM25/dense/SAE surfaces for every query shard. This
# runner prepares one selected-query root per dataset/split, runs the indexed
# full-corpus evaluator once, converts rankings to the strict Stage-B row
# schema, then merges all row roots with preflight checks.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PRIMARY_HOST="${PRIMARY_HOST:-spark-2}"
PRIMARY_SSH_OPTS="${PRIMARY_SSH_OPTS:-}"
PRIMARY_PUSH="${PRIMARY_PUSH:-huoju@100.79.155.97}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/huoju/leask}"
REPO_DIR="${REPO_DIR:-$REMOTE_ROOT/psql_bm25s_sae}"
DIFFSAE_DIR="${DIFFSAE_DIR:-$REMOTE_ROOT/diffsae-codex}"
RUNS_ROOT="${RUNS_ROOT:-$REMOTE_ROOT/runs}"
DATA_ROOT="${DATA_ROOT:-$REMOTE_ROOT/data}"
LOG_ROOT="${LOG_ROOT:-$REMOTE_ROOT/logs}"
IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}"

RUN_NAME="${RUN_NAME:-ii42-m180b-indexed-m150c6-v1}"
SESSION_PREFIX="${SESSION_PREFIX:-ii42_m180b_indexed_m150c6_v1}"
CLEAN_START="${CLEAN_START:-0}"

BEIR_ROOT="${BEIR_ROOT:-$DATA_ROOT/beir_official}"
MATERIALIZED_ROOT="${MATERIALIZED_ROOT:-$RUNS_ROOT/m150-beir-full-pplx}"
STAGE_A_RUN="${STAGE_A_RUN:-ii42-m180a-clean-stagea-v1}"
STAGE_A_CKPT="${STAGE_A_CKPT:-$RUNS_ROOT/$STAGE_A_RUN/bm25sae_stagea_latest.pt}"

INDEX_ROOT="${INDEX_ROOT:-$RUNS_ROOT/$RUN_NAME-indexed-roots}"
TRAIN_ROWS="${TRAIN_ROWS:-$RUNS_ROOT/$RUN_NAME-candidate-rows}"
EVAL_ROWS="${EVAL_ROWS:-$RUNS_ROOT/$RUN_NAME-eval-candidate-rows}"
PREFLIGHT_ROOT="${PREFLIGHT_ROOT:-$RUNS_ROOT/$RUN_NAME-preflight}"

STREAM_TRAIN_SPECS="${STREAM_TRAIN_SPECS:-fiqa:train:0:0,nfcorpus:train:0:0,scifact:train:0:0,msmarco:train:6000:6000,hotpotqa:train:6000:6000,fever:train:6000:6000,dbpedia-entity:dev:6000:6000}"
STREAM_EVAL_SPECS="${STREAM_EVAL_SPECS:-fiqa:dev:0:0,nfcorpus:dev:0:0,quora:dev:1500:1500,msmarco:dev:1200:1200,hotpotqa:dev:1200:1200,fever:dev:1200:1200}"
HOSTS="${HOSTS:-spark2:spark-2:train=hotpotqa|train|6000|6000,train=fever|train|6000|6000,train=dbpedia-entity|dev|6000|6000,validation=fiqa|dev|0|0,validation=nfcorpus|dev|0|0,validation=quora|dev|1500|1500,validation=fever|dev|1200|1200;spark1:huoju@100.123.2.95:train=fiqa|train|0|0,train=nfcorpus|train|0|0,train=scifact|train|0|0,train=msmarco|train|6000|6000,validation=msmarco|dev|1200|1200,validation=hotpotqa|dev|1200|1200}"
HOST_LABELS="${HOST_LABELS:-spark2,spark1}"

CANDIDATE_K="${CANDIDATE_K:-192}"
SOURCE_TOP_K="${SOURCE_TOP_K:-500}"
TOP_K="${TOP_K:-500}"
DOC_BATCH_SIZE="${DOC_BATCH_SIZE:-4096}"
SAE_DOC_BATCH_SIZE="${SAE_DOC_BATCH_SIZE:-4096}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"
SAE_DOC_ACTIVE_K="${SAE_DOC_ACTIVE_K:-96}"
SAE_QUERY_ACTIVE_K="${SAE_QUERY_ACTIVE_K:-96}"
SAE_MAX_DF_RATIO="${SAE_MAX_DF_RATIO:-1.0}"
BM25_MAX_DF_RATIO="${BM25_MAX_DF_RATIO:-0.30}"
SEED="${SEED:-1609}"

BUILDER_TEACHER_DENSE_WEIGHT="${BUILDER_TEACHER_DENSE_WEIGHT:-0.80}"
BUILDER_TEACHER_FUSION_RANK_WEIGHT="${BUILDER_TEACHER_FUSION_RANK_WEIGHT:-0.75}"
BUILDER_TEACHER_BM25_RANK_WEIGHT="${BUILDER_TEACHER_BM25_RANK_WEIGHT:-0.05}"
BUILDER_TEACHER_SAE_RANK_WEIGHT="${BUILDER_TEACHER_SAE_RANK_WEIGHT:-0.0}"
BUILDER_ROW_WEIGHT_BM25_SAE_HIT="${BUILDER_ROW_WEIGHT_BM25_SAE_HIT:-1.25}"
BUILDER_ROW_WEIGHT_SAE_LOST="${BUILDER_ROW_WEIGHT_SAE_LOST:-4.0}"
BUILDER_ROW_WEIGHT_BM25_LOST="${BUILDER_ROW_WEIGHT_BM25_LOST:-2.5}"
BUILDER_ROW_WEIGHT_DENSE_GAP="${BUILDER_ROW_WEIGHT_DENSE_GAP:-4.0}"
BUILDER_ROW_WEIGHT_RANK_REGRESSION="${BUILDER_ROW_WEIGHT_RANK_REGRESSION:-4.0}"
BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="${BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE:-2.0}"
BUILDER_ROW_WEIGHT_NOT_RETRIEVED="${BUILDER_ROW_WEIGHT_NOT_RETRIEVED:-1.5}"
BUILDER_RANK_REGRESSION_ANCHOR_TOP_K="${BUILDER_RANK_REGRESSION_ANCHOR_TOP_K:-50}"
BUILDER_RANK_REGRESSION_MARGIN="${BUILDER_RANK_REGRESSION_MARGIN:-12}"

ssh_cmd_for_label() {
    local label="$1"
    if [ "$label" = "spark1" ] && [ -n "${SPARK1_SSH_OPTS:-}" ]; then
        printf 'ssh %s' "$SPARK1_SSH_OPTS"
    elif [ "$label" = "spark2" ] && [ -n "${SPARK2_SSH_OPTS:-}" ]; then
        printf 'ssh %s' "$SPARK2_SSH_OPTS"
    else
        printf 'ssh'
    fi
}

deploy_scripts() {
    local label="$1"
    local host="$2"
    local ssh_cmd
    local rsh=(ssh)
    ssh_cmd="$(ssh_cmd_for_label "$label")"
    read -r -a rsh <<< "$ssh_cmd"
    rsync -az -e "${rsh[*]}" \
        "$SCRIPT_DIR/research_sae_prepare_indexed_stageb_root.py" \
        "$SCRIPT_DIR/research_sae_build_indexed_bm25_dense_sae_rows.py" \
        "$SCRIPT_DIR/research_sae_m110_streaming_full_corpus_eval.py" \
        "$SCRIPT_DIR/research_sae_build_streaming_bm25_dense_qrels_rows.py" \
        "$SCRIPT_DIR/research_sae_build_streaming_dense_qrels_rows.py" \
        "$SCRIPT_DIR/research_sae_build_streaming_bm25_dense_sae_qrels_rows.py" \
        "$SCRIPT_DIR/research_sae_checkpoint_scales.py" \
        "$SCRIPT_DIR/research_sae_common.py" \
        "$SCRIPT_DIR/research_sae_merge_candidate_rows.py" \
        "$SCRIPT_DIR/research_sae_stageb_preflight.py" \
        "$host:$REPO_DIR/scripts/"
}

run_remote_worker() {
    local label="$1"
    local host="$2"
    local specs="$3"
    local session="${SESSION_PREFIX}_${label}"
    local log="$LOG_ROOT/${session}.log"
    local ssh_cmd
    local specs_b64
    ssh_cmd="$(ssh_cmd_for_label "$label")"
    specs_b64="$(printf '%s' "$specs" | base64 | tr -d '\n')"
    read -r -a ssh_cmd_array <<< "$ssh_cmd"
    "${ssh_cmd_array[@]}" "$host" \
        LABEL="$label" \
        SPECS_B64="$specs_b64" \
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
        INDEX_ROOT="$INDEX_ROOT" \
        CANDIDATE_K="$CANDIDATE_K" \
        SOURCE_TOP_K="$SOURCE_TOP_K" \
        TOP_K="$TOP_K" \
        DOC_BATCH_SIZE="$DOC_BATCH_SIZE" \
        SAE_DOC_BATCH_SIZE="$SAE_DOC_BATCH_SIZE" \
        QUERY_BATCH_SIZE="$QUERY_BATCH_SIZE" \
        SAE_DOC_ACTIVE_K="$SAE_DOC_ACTIVE_K" \
        SAE_QUERY_ACTIVE_K="$SAE_QUERY_ACTIVE_K" \
        SAE_MAX_DF_RATIO="$SAE_MAX_DF_RATIO" \
        BM25_MAX_DF_RATIO="$BM25_MAX_DF_RATIO" \
        SEED="$SEED" \
        PRIMARY_PUSH="$PRIMARY_PUSH" \
        BUILDER_TEACHER_DENSE_WEIGHT="$BUILDER_TEACHER_DENSE_WEIGHT" \
        BUILDER_TEACHER_FUSION_RANK_WEIGHT="$BUILDER_TEACHER_FUSION_RANK_WEIGHT" \
        BUILDER_TEACHER_BM25_RANK_WEIGHT="$BUILDER_TEACHER_BM25_RANK_WEIGHT" \
        BUILDER_TEACHER_SAE_RANK_WEIGHT="$BUILDER_TEACHER_SAE_RANK_WEIGHT" \
        BUILDER_ROW_WEIGHT_BM25_SAE_HIT="$BUILDER_ROW_WEIGHT_BM25_SAE_HIT" \
        BUILDER_ROW_WEIGHT_SAE_LOST="$BUILDER_ROW_WEIGHT_SAE_LOST" \
        BUILDER_ROW_WEIGHT_BM25_LOST="$BUILDER_ROW_WEIGHT_BM25_LOST" \
        BUILDER_ROW_WEIGHT_DENSE_GAP="$BUILDER_ROW_WEIGHT_DENSE_GAP" \
        BUILDER_ROW_WEIGHT_RANK_REGRESSION="$BUILDER_ROW_WEIGHT_RANK_REGRESSION" \
        BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE="$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE" \
        BUILDER_ROW_WEIGHT_NOT_RETRIEVED="$BUILDER_ROW_WEIGHT_NOT_RETRIEVED" \
        BUILDER_RANK_REGRESSION_ANCHOR_TOP_K="$BUILDER_RANK_REGRESSION_ANCHOR_TOP_K" \
        BUILDER_RANK_REGRESSION_MARGIN="$BUILDER_RANK_REGRESSION_MARGIN" \
        bash -s <<'REMOTE'
set -euo pipefail
SPECS="$(printf '%s' "$SPECS_B64" | base64 -d)"

mkdir -p "$LOG_ROOT" "$INDEX_ROOT" "$RUNS_ROOT/$RUN_NAME-job"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true

    cat > "$RUNS_ROOT/$RUN_NAME-job/worker_${LABEL}.sh" <<'WORKER'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
mkdir -p "$REMOTE_ROOT/container-home"

safe_name() {
    local split="$1" dataset="$2" qrel="$3" max="$4" pool="$5"
    printf '%s_%s_%s_max%s_pool%s' "$split" "$dataset" "$qrel" "$max" "$pool" |
        tr '/:' '__'
}

run_spec() {
    local split="$1" dataset="$2" qrel="$3" max_queries="$4" pool="$5"
    local safe
    safe="$(safe_name "$split" "$dataset" "$qrel" "$max_queries" "$pool")"
    local root="$INDEX_ROOT/$split/$safe"
    local work="$root/work"
    local eval_root="$root/eval"
    local rows="$root/rows"
    if [ -s "$rows/candidate_rows.jsonl" ] &&
        [ -s "$rows/indexed_stageb_rows_summary.json" ]; then
        echo "reuse indexed rows $safe"
        return
    fi
    mkdir -p "$root"
    local container="${SESSION}_${safe}"
    docker rm -f "$container" >/dev/null 2>&1 || true
	    docker run --rm \
	        --name "$container" \
	        --gpus all \
	        --user "$(id -u):$(id -g)" \
	        --shm-size 8g \
	        -e HOME="$REMOTE_ROOT/container-home" \
	        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -v "$REPO_DIR:/workspace" \
        -v "$DIFFSAE_DIR:/diffsae-codex" \
        -v "$REMOTE_ROOT:$REMOTE_ROOT" \
        -w /workspace \
        "$IMAGE" \
        bash -lc "
set -euo pipefail
export PYTHONPATH=/workspace/scripts:/diffsae-codex/src
python3 scripts/research_sae_prepare_indexed_stageb_root.py \
    --beir-root '$BEIR_ROOT' \
    --materialized-root '$MATERIALIZED_ROOT' \
    --dataset '$dataset' \
    --qrel-split '$qrel' \
    --output-root '$work' \
    --max-queries '$max_queries' \
    --query-pool-size '$pool' \
    --query-selection-mode random \
    --seed '$SEED' \
    --expected-dim 1024 \
    --validate-qrel-docs
read SAE_WEIGHT BM25_WEIGHT < <(
    python3 scripts/research_sae_checkpoint_scales.py '$STAGE_A_CKPT'
)
python3 scripts/research_sae_m110_streaming_full_corpus_eval.py \
    --corpus-root '$work' \
    --checkpoint '$STAGE_A_CKPT' \
    --output-dir '$eval_root' \
    --write-rankings \
    --score-fusion-sae-weight \"\$SAE_WEIGHT\" \
    --score-fusion-bm25-weight \"\$BM25_WEIGHT\" \
    --doc-active-k '$SAE_DOC_ACTIVE_K' \
    --query-active-k '$SAE_QUERY_ACTIVE_K' \
    --max-df-ratio '$SAE_MAX_DF_RATIO' \
    --top-k '$TOP_K' \
    --query-batch-size '$QUERY_BATCH_SIZE' \
    --doc-batch-size '$DOC_BATCH_SIZE' \
    --sae-doc-batch-size '$SAE_DOC_BATCH_SIZE' \
    --bm25-max-df-ratio '$BM25_MAX_DF_RATIO' \
    --device cuda
python3 scripts/research_sae_build_indexed_bm25_dense_sae_rows.py \
    --corpus-root '$work' \
    --rankings '$eval_root/m110_full_corpus_rankings.jsonl' \
    --output-root '$rows' \
    --candidate-k '$CANDIDATE_K' \
    --source-top-k '$SOURCE_TOP_K' \
    --max-rows '$max_queries' \
    --seed '$SEED' \
    --split '$split' \
    --source-family '$RUN_NAME:$split:$dataset:$qrel' \
    --teacher-dense-weight '$BUILDER_TEACHER_DENSE_WEIGHT' \
    --teacher-fusion-rank-weight '$BUILDER_TEACHER_FUSION_RANK_WEIGHT' \
    --teacher-bm25-rank-weight '$BUILDER_TEACHER_BM25_RANK_WEIGHT' \
    --teacher-sae-rank-weight '$BUILDER_TEACHER_SAE_RANK_WEIGHT' \
    --row-weight-bm25-sae-hit '$BUILDER_ROW_WEIGHT_BM25_SAE_HIT' \
    --row-weight-sae-lost '$BUILDER_ROW_WEIGHT_SAE_LOST' \
    --row-weight-bm25-lost '$BUILDER_ROW_WEIGHT_BM25_LOST' \
    --row-weight-dense-gap '$BUILDER_ROW_WEIGHT_DENSE_GAP' \
    --row-weight-rank-regression '$BUILDER_ROW_WEIGHT_RANK_REGRESSION' \
    --row-weight-bm25-false-positive \
        '$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE' \
    --row-weight-not-retrieved '$BUILDER_ROW_WEIGHT_NOT_RETRIEVED' \
    --rank-regression-anchor-top-k \
        '$BUILDER_RANK_REGRESSION_ANCHOR_TOP_K' \
    --rank-regression-margin '$BUILDER_RANK_REGRESSION_MARGIN'
"
}

IFS="," read -ra spec_items <<< "$SPECS"
for item in "${spec_items[@]}"; do
    [ -n "$item" ] || continue
    IFS="=" read -r split payload <<< "$item"
    IFS="|" read -r dataset qrel max_queries pool <<< "$payload"
    echo "== $(date -Is) indexed $split $dataset $qrel =="
    run_spec "$split" "$dataset" "$qrel" "$max_queries" "$pool"
done

if [ "$LABEL" != "spark2" ]; then
    rsync -az -e "ssh -o StrictHostKeyChecking=accept-new" \
        "$INDEX_ROOT/" "$PRIMARY_PUSH:$INDEX_ROOT/"
    ssh -o StrictHostKeyChecking=accept-new "$PRIMARY_PUSH" \
        "mkdir -p '$INDEX_ROOT' && touch '$INDEX_ROOT/host_done_$LABEL'"
fi
touch "$INDEX_ROOT/host_done_$LABEL"
echo "worker $LABEL done"
WORKER

chmod +x "$RUNS_ROOT/$RUN_NAME-job/worker_${LABEL}.sh"
tmux new-session -d -s "$SESSION" \
    "env LABEL='$LABEL' SPECS='$SPECS' REMOTE_ROOT='$REMOTE_ROOT' \
REPO_DIR='$REPO_DIR' DIFFSAE_DIR='$DIFFSAE_DIR' RUNS_ROOT='$RUNS_ROOT' \
LOG_ROOT='$LOG_ROOT' IMAGE='$IMAGE' RUN_NAME='$RUN_NAME' \
SESSION='$SESSION' BEIR_ROOT='$BEIR_ROOT' \
MATERIALIZED_ROOT='$MATERIALIZED_ROOT' STAGE_A_CKPT='$STAGE_A_CKPT' \
INDEX_ROOT='$INDEX_ROOT' CANDIDATE_K='$CANDIDATE_K' \
SOURCE_TOP_K='$SOURCE_TOP_K' TOP_K='$TOP_K' \
DOC_BATCH_SIZE='$DOC_BATCH_SIZE' SAE_DOC_BATCH_SIZE='$SAE_DOC_BATCH_SIZE' \
QUERY_BATCH_SIZE='$QUERY_BATCH_SIZE' SAE_DOC_ACTIVE_K='$SAE_DOC_ACTIVE_K' \
SAE_QUERY_ACTIVE_K='$SAE_QUERY_ACTIVE_K' \
SAE_MAX_DF_RATIO='$SAE_MAX_DF_RATIO' \
BM25_MAX_DF_RATIO='$BM25_MAX_DF_RATIO' SEED='$SEED' \
PRIMARY_PUSH='$PRIMARY_PUSH' \
BUILDER_TEACHER_DENSE_WEIGHT='$BUILDER_TEACHER_DENSE_WEIGHT' \
BUILDER_TEACHER_FUSION_RANK_WEIGHT='$BUILDER_TEACHER_FUSION_RANK_WEIGHT' \
BUILDER_TEACHER_BM25_RANK_WEIGHT='$BUILDER_TEACHER_BM25_RANK_WEIGHT' \
BUILDER_TEACHER_SAE_RANK_WEIGHT='$BUILDER_TEACHER_SAE_RANK_WEIGHT' \
BUILDER_ROW_WEIGHT_BM25_SAE_HIT='$BUILDER_ROW_WEIGHT_BM25_SAE_HIT' \
BUILDER_ROW_WEIGHT_SAE_LOST='$BUILDER_ROW_WEIGHT_SAE_LOST' \
BUILDER_ROW_WEIGHT_BM25_LOST='$BUILDER_ROW_WEIGHT_BM25_LOST' \
BUILDER_ROW_WEIGHT_DENSE_GAP='$BUILDER_ROW_WEIGHT_DENSE_GAP' \
BUILDER_ROW_WEIGHT_RANK_REGRESSION='$BUILDER_ROW_WEIGHT_RANK_REGRESSION' \
BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE='$BUILDER_ROW_WEIGHT_BM25_FALSE_POSITIVE' \
BUILDER_ROW_WEIGHT_NOT_RETRIEVED='$BUILDER_ROW_WEIGHT_NOT_RETRIEVED' \
BUILDER_RANK_REGRESSION_ANCHOR_TOP_K='$BUILDER_RANK_REGRESSION_ANCHOR_TOP_K' \
BUILDER_RANK_REGRESSION_MARGIN='$BUILDER_RANK_REGRESSION_MARGIN' \
bash '$RUNS_ROOT/$RUN_NAME-job/worker_${LABEL}.sh' 2>&1 | tee '$LOG'"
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
        INDEX_ROOT="$INDEX_ROOT" \
        TRAIN_ROWS="$TRAIN_ROWS" \
        EVAL_ROWS="$EVAL_ROWS" \
        PREFLIGHT_ROOT="$PREFLIGHT_ROOT" \
        STREAM_TRAIN_SPECS="$STREAM_TRAIN_SPECS" \
        STREAM_EVAL_SPECS="$STREAM_EVAL_SPECS" \
        CANDIDATE_K="$CANDIDATE_K" \
        STAGE_A_CKPT="$STAGE_A_CKPT" \
        MATERIALIZED_ROOT="$MATERIALIZED_ROOT" \
        BEIR_ROOT="$BEIR_ROOT" \
        HOST_LABELS="$HOST_LABELS" \
        bash -s <<'REMOTE'
set -euo pipefail

mkdir -p "$LOG_ROOT" "$RUNS_ROOT/$RUN_NAME-job"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true

cat > "$RUNS_ROOT/$RUN_NAME-job/collector.sh" <<'COLLECTOR'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="$REPO_DIR/scripts:${PYTHONPATH:-}"

IFS="," read -ra labels <<< "$HOST_LABELS"
for label in "${labels[@]}"; do
    marker="$INDEX_ROOT/host_done_$label"
    echo "waiting for $marker"
    until [ -f "$marker" ]; do
        sleep 60
    done
done

input_args_for_specs() {
    local specs="$1" split="$2"
    IFS="," read -ra items <<< "$specs"
    for item in "${items[@]}"; do
        IFS=":" read -r dataset qrel max_queries pool <<< "$item"
        safe=$(printf '%s_%s_%s_max%s_pool%s' \
            "$split" "$dataset" "$qrel" "$max_queries" "$pool" |
            tr '/:' '__')
        root="$INDEX_ROOT/$split/$safe/rows"
        if [ ! -s "$root/candidate_rows.jsonl" ]; then
            echo "missing indexed rows: $root" >&2
            exit 1
        fi
        printf -- ' --input-root %q' "$root"
    done
}

rm -rf "$TRAIN_ROWS" "$EVAL_ROWS" "$PREFLIGHT_ROOT"
mkdir -p "$PREFLIGHT_ROOT"

eval "python3 '$REPO_DIR/scripts/research_sae_merge_candidate_rows.py' \
    $(input_args_for_specs "$STREAM_TRAIN_SPECS" train) \
    --output-root '$TRAIN_ROWS' \
    --corpus-root '$INDEX_ROOT/unused' \
    --source-prefix '$RUN_NAME:train' \
    --split train \
    --write-filtered-corpus"

eval "python3 '$REPO_DIR/scripts/research_sae_merge_candidate_rows.py' \
    $(input_args_for_specs "$STREAM_EVAL_SPECS" validation) \
    --output-root '$EVAL_ROWS' \
    --corpus-root '$INDEX_ROOT/unused' \
    --source-prefix '$RUN_NAME:validation' \
    --split validation \
    --write-filtered-corpus"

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
    --output "$PREFLIGHT_ROOT/indexed_post_merge.json"

touch "$RUNS_ROOT/$RUN_NAME-rows-ready"
echo "indexed rows ready: $TRAIN_ROWS $EVAL_ROWS"
COLLECTOR

chmod +x "$RUNS_ROOT/$RUN_NAME-job/collector.sh"
tmux new-session -d -s "$SESSION" \
    "env REMOTE_ROOT='$REMOTE_ROOT' REPO_DIR='$REPO_DIR' \
RUNS_ROOT='$RUNS_ROOT' LOG_ROOT='$LOG_ROOT' RUN_NAME='$RUN_NAME' \
SESSION='$SESSION' INDEX_ROOT='$INDEX_ROOT' TRAIN_ROWS='$TRAIN_ROWS' \
EVAL_ROWS='$EVAL_ROWS' PREFLIGHT_ROOT='$PREFLIGHT_ROOT' \
STREAM_TRAIN_SPECS='$STREAM_TRAIN_SPECS' \
STREAM_EVAL_SPECS='$STREAM_EVAL_SPECS' CANDIDATE_K='$CANDIDATE_K' \
STAGE_A_CKPT='$STAGE_A_CKPT' MATERIALIZED_ROOT='$MATERIALIZED_ROOT' \
BEIR_ROOT='$BEIR_ROOT' HOST_LABELS='$HOST_LABELS' \
bash '$RUNS_ROOT/$RUN_NAME-job/collector.sh' 2>&1 | tee '$LOG'"
echo "started collector session=$SESSION log=$LOG"
REMOTE
}

IFS=";" read -ra host_specs <<< "$HOSTS"
echo "deploying indexed row scripts"
for host_spec in "${host_specs[@]}"; do
    [ -n "$host_spec" ] || continue
    IFS=":" read -r label host specs <<< "$host_spec"
    deploy_scripts "$label" "$host"
done

if [ "$CLEAN_START" = "1" ]; then
    ssh "$PRIMARY_HOST" "rm -rf '$INDEX_ROOT' '$TRAIN_ROWS' '$EVAL_ROWS' '$PREFLIGHT_ROOT' '$RUNS_ROOT/$RUN_NAME-rows-ready'"
fi

for host_spec in "${host_specs[@]}"; do
    [ -n "$host_spec" ] || continue
    IFS=":" read -r label host specs <<< "$host_spec"
    run_remote_worker "$label" "$host" "$specs"
done
start_collector

echo "started indexed rows run: $RUN_NAME"
echo "ready marker: $PRIMARY_HOST:$RUNS_ROOT/$RUN_NAME-rows-ready"
