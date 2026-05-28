#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
BEIR_ROOT=${BEIR_ROOT:-/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/beir_official}
OUTPUT_ROOT=${OUTPUT_ROOT:-/Volumes/Betty/Tmp/m150-beir-prepared-local}
LOG_ROOT=${LOG_ROOT:-$REPO_ROOT/results/sae/m150}
SESSION=${SESSION:-m150_prepare_inputs_local}
DATASETS=${DATASETS:-"msmarco fever climate-fever"}
MAX_TEXT_CHARS=${MAX_TEXT_CHARS:-6000}
SYNTHETIC_QUERY_LIMIT=${SYNTHETIC_QUERY_LIMIT:-50000}
SYNTHETIC_QUERY_STRIDE=${SYNTHETIC_QUERY_STRIDE:-100}

mkdir -p "$LOG_ROOT"
LOG_PATH=${LOG_PATH:-$LOG_ROOT/$SESSION.log}

RUN_SCRIPT="$LOG_ROOT/$SESSION.sh"
cat >"$RUN_SCRIPT" <<SCRIPT
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH='$REPO_ROOT/scripts'
for dataset in $DATASETS; do
    marker='$OUTPUT_ROOT'/"\$dataset"/.prepared_done
    if [ -f "\$marker" ]; then
        echo "skip completed \$dataset"
        continue
    fi
    echo "prepare \$dataset"
    python3 '$REPO_ROOT/scripts/research_sae_m150_prepare_beir_dataset.py' \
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
