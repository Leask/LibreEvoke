#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
RUNS_ROOT=${RUNS_ROOT:-/home/huoju/leask/runs}
OFFICIAL_ROOT=${OFFICIAL_ROOT:-"$RUNS_ROOT/ii42-m190-m150-fusionnorm-strictscale-v1-official-full-corpus-gate/all-test"}
SCORER_ROOT=${SCORER_ROOT:-"$RUNS_ROOT/ii42-m212-natural-source-scorer-lodo-v1"}
OUT_ROOT=${OUT_ROOT:-"$RUNS_ROOT/ii42-m212-natural-source-scorer-lodo-blend-v1"}
SESSION=${SESSION:-ii42_m212_natural_source_scorer_lodo_blend_v1}
LOG=${LOG:-/home/huoju/leask/logs/$SESSION.log}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
DATASETS=${DATASETS:-"nfcorpus scifact arguana scidocs fiqa trec-covid webis-touche2020"}
ALPHAS=${ALPHAS:-"0.05 0.10 0.20 0.35 0.50 0.75 1.00"}

mkdir -p /home/huoju/leask/logs /home/huoju/leask/container-home
rm -rf "$OUT_ROOT"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$SESSION" >/dev/null 2>&1 || true

cat > "$RUNS_ROOT/m212_lodo_blend_container.sh" <<'INNER'
#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=/workspace/scripts

for holdout in $DATASETS; do
    rankings="$OFFICIAL_ROOT/$holdout/eval/m110_full_corpus_rankings.jsonl"
    scorer="$SCORER_ROOT/$holdout/scorer/source_scorer_best.pt"
    if [ ! -f "$rankings" ] || [ ! -f "$scorer" ]; then
        echo "skip $holdout rankings=$rankings scorer=$scorer" >&2
        continue
    fi
    for alpha in $ALPHAS; do
        safe_alpha=${alpha/./p}
        out="$OUT_ROOT/$holdout/alpha-$safe_alpha"
        mkdir -p "$out"
        echo "==holdout=$holdout alpha=$alpha"
        python3 scripts/research_sae_m212_apply_source_scorer.py \
            --rankings "$rankings" \
            --scorer "$scorer" \
            --output-dir "$out" \
            --top-k 100 \
            --candidate-sources bm25,sae,bm25_sae_score_fusion \
            --blend-base bm25_sae_score_fusion \
            --blend-alpha "$alpha" \
            --device cpu > "$out.log"
    done
done

python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ['OUT_ROOT'])
rows = []
for path in sorted(root.glob('*/alpha-*/m212_source_scorer_transfer.json')):
    holdout = path.parts[-3]
    alpha = path.parts[-2].removeprefix('alpha-').replace('p', '.')
    data = json.loads(path.read_text())
    metrics = data['metrics']
    row = {
        'alpha': float(alpha),
        'holdout': holdout,
    }
    for key in ['bm25_sae_score_fusion', 'dense', 'm212_source_scorer']:
        values = metrics.get(key, {})
        row[f'{key}/recall@100'] = values.get('recall@100')
        row[f'{key}/mrr@20'] = values.get('mrr@20')
        row[f'{key}/ndcg@10'] = values.get('ndcg@10')
        row[f'{key}/map@100'] = values.get('map@100')
    rows.append(row)

by_alpha = {}
for row in rows:
    alpha = row['alpha']
    by_alpha.setdefault(alpha, []).append(row)
summary = []
for alpha, alpha_rows in sorted(by_alpha.items()):
    out = {'alpha': alpha, 'datasets': len(alpha_rows)}
    for key in ['bm25_sae_score_fusion', 'dense', 'm212_source_scorer']:
        for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']:
            name = f'{key}/{metric}'
            values = [row[name] for row in alpha_rows if row.get(name) is not None]
            out[name] = sum(values) / max(1, len(values))
    summary.append(out)
print(json.dumps(summary, indent=2, sort_keys=True))
(root / 'blend_summary.json').write_text(
    json.dumps(summary, indent=2, sort_keys=True) + '\n',
)
(root / 'blend_rows.json').write_text(
    json.dumps(rows, indent=2, sort_keys=True) + '\n',
)
PY
INNER
chmod +x "$RUNS_ROOT/m212_lodo_blend_container.sh"

uid_num=$(id -u)
gid_num=$(id -g)

tmux new-session -d -s "$SESSION" \
    "docker run --rm --name $SESSION --gpus all --ipc=host --shm-size 4g \
        --user $uid_num:$gid_num \
        -e DATASETS='$DATASETS' \
        -e ALPHAS='$ALPHAS' \
        -e OFFICIAL_ROOT='$OFFICIAL_ROOT' \
        -e SCORER_ROOT='$SCORER_ROOT' \
        -e OUT_ROOT='$OUT_ROOT' \
        -v /home/huoju/leask:/home/huoju/leask \
        -v $REPO:/workspace \
        -w /workspace \
        $IMAGE bash $RUNS_ROOT/m212_lodo_blend_container.sh \
        2>&1 | tee $LOG"

echo "started $SESSION $LOG $OUT_ROOT"
