#!/usr/bin/env bash

set -euo pipefail

XIAONI_HOST=${XIAONI_HOST:-xiaoni-mbp.local}
REMOTE_REPO=${REMOTE_REPO:-/Users/leask/Documents/II/psql_bm25s_sae}
REMOTE_TMP=${REMOTE_TMP:-/Users/leask/Tmp}
BEIR_ROOT=${BEIR_ROOT:-$REMOTE_TMP/psql_bm25s_sae_data/beir_official}
OUTPUT_ROOT=${OUTPUT_ROOT:-$REMOTE_TMP/m150-beir-prepared-xiaoni}
LOG_ROOT=${LOG_ROOT:-$REMOTE_TMP/m150-logs}
SESSION=${SESSION:-m150_prepare_inputs_xiaoni}
DATASETS=${DATASETS:-"hotpotqa dbpedia-entity cqadupstack webis-touche2020"}
MAX_TEXT_CHARS=${MAX_TEXT_CHARS:-6000}
SYNTHETIC_QUERY_LIMIT=${SYNTHETIC_QUERY_LIMIT:-50000}
SYNTHETIC_QUERY_STRIDE=${SYNTHETIC_QUERY_STRIDE:-100}

DATASETS_SEP=${DATASETS// /,}

ssh "$XIAONI_HOST" env \
    REMOTE_REPO="$REMOTE_REPO" \
    BEIR_ROOT="$BEIR_ROOT" \
    OUTPUT_ROOT="$OUTPUT_ROOT" \
    LOG_ROOT="$LOG_ROOT" \
    SESSION="$SESSION" \
    DATASETS_SEP="$DATASETS_SEP" \
    MAX_TEXT_CHARS="$MAX_TEXT_CHARS" \
    SYNTHETIC_QUERY_LIMIT="$SYNTHETIC_QUERY_LIMIT" \
    SYNTHETIC_QUERY_STRIDE="$SYNTHETIC_QUERY_STRIDE" \
    bash -s <<'REMOTE'
set -euo pipefail

DATASETS=${DATASETS_SEP//,/ }

mkdir -p "$LOG_ROOT"
RUN_SCRIPT="$LOG_ROOT/$SESSION.sh"
LOG_PATH="$LOG_ROOT/$SESSION.log"

cat >"$RUN_SCRIPT" <<SCRIPT
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH='$REMOTE_REPO/scripts'
for dataset in $DATASETS; do
    marker='$OUTPUT_ROOT'/"\$dataset"/.prepared_done
    if [ -f "\$marker" ]; then
        echo "skip completed \$dataset"
        continue
    fi
    echo "prepare \$dataset"
    python3 '$REMOTE_REPO/scripts/research_sae_m150_prepare_beir_dataset.py' \
        --beir-root '$BEIR_ROOT' \
        --dataset "\$dataset" \
        --output-root '$OUTPUT_ROOT' \
        --max-text-chars '$MAX_TEXT_CHARS' \
        --synthetic-query-limit '$SYNTHETIC_QUERY_LIMIT' \
        --synthetic-query-stride '$SYNTHETIC_QUERY_STRIDE'
    touch "\$marker"
done
SCRIPT

chmod +x "$RUN_SCRIPT"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
tmux new-session -d -s "$SESSION" \
    "bash '$RUN_SCRIPT' 2>&1 | tee '$LOG_PATH'"
echo "started $SESSION; log=$LOG_PATH; output=$OUTPUT_ROOT"
REMOTE
