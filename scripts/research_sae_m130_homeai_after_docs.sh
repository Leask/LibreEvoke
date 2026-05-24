#!/usr/bin/env bash
set -euo pipefail

EXPECTED_DOCS="${EXPECTED_DOCS:-30059}"
HOME_ROOT="${HOME_ROOT:-/home/huoju/leask}"
SPARK_HOST="${SPARK_HOST:-huoju@100.123.2.95}"

EMBED_DIR="$HOME_ROOT/runs/m130-pplx-embeddings"
DOC_EMBEDDINGS="$EMBED_DIR/documents.pplx.jsonl"
QUERY_EMBEDDINGS="$EMBED_DIR/queries.pplx.jsonl"
INPUT_DIR="$HOME_ROOT/runs/m130-pplx-input"
CORPUS_ROOT="$HOME_ROOT/runs/m130-pplx-corpus"
REPO_ROOT="$HOME_ROOT/psql_bm25s_sae"
LOG_PATH="$EMBED_DIR/pipeline.log"

timestamp() {
    date -u '+%Y-%m-%dT%H:%M:%SZ'
}

count_lines() {
    if [ -f "$1" ]; then
        wc -l < "$1" | tr -d ' '
    else
        echo 0
    fi
}

exec > >(tee -a "$LOG_PATH") 2>&1

echo "[$(timestamp)] waiting for pplx document embeddings"
while true; do
    count="$(count_lines "$DOC_EMBEDDINGS")"
    echo "[$(timestamp)] documents=$count/$EXPECTED_DOCS"
    if [ "$count" -ge "$EXPECTED_DOCS" ]; then
        break
    fi
    if ! tmux has-session -t m130_pplx_docs 2>/dev/null; then
        echo 'm130_pplx_docs stopped before expected count' >&2
        exit 1
    fi
    sleep 60
done

cd "$REPO_ROOT"
python3 scripts/research_sae_m130_build_embedding_corpus.py \
    --documents "$DOC_EMBEDDINGS" \
    --queries "$QUERY_EMBEDDINGS" \
    --qrels "$INPUT_DIR/quality_qrels.json" \
    --output-root "$CORPUS_ROOT"

echo "[$(timestamp)] syncing pplx corpus to spark"
tar -C "$HOME_ROOT/runs" -czf - m130-pplx-corpus | \
    ssh -o StrictHostKeyChecking=accept-new "$SPARK_HOST" \
        'mkdir -p /home/huoju/leask/runs && tar -C /home/huoju/leask/runs -xzf -'

echo "[$(timestamp)] launching spark pplx dense baseline"
ssh -o StrictHostKeyChecking=accept-new "$SPARK_HOST" bash -s <<'EOS'
cat > /tmp/m130_pplx_dense_eval.sh <<'SCRIPT'
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /home/huoju/leask/runs/m130-pplx-dense-baseline
docker run --rm --gpus all --ipc=host \
    -v /home/huoju/leask:/home/huoju/leask \
    -w /home/huoju/leask/psql_bm25s_sae \
    leask/psql-bm25s-sae:pytorch26.03 \
    bash -lc 'set -euo pipefail; PYTHONPATH=scripts python3 scripts/research_sae_m110_full_corpus_index_eval.py --corpus-root /home/huoju/leask/runs/m130-pplx-corpus --output-dir /home/huoju/leask/runs/m130-pplx-dense-baseline --skip-sae --write-rankings 2>&1 | tee /home/huoju/leask/runs/m130-pplx-dense-baseline/run.log'
SCRIPT
chmod +x /tmp/m130_pplx_dense_eval.sh
tmux kill-session -t m130_pplx_dense_eval 2>/dev/null || true
tmux new -d -s m130_pplx_dense_eval /tmp/m130_pplx_dense_eval.sh
EOS

echo "[$(timestamp)] pipeline launched"
