#!/usr/bin/env bash
set -euo pipefail

REPO=${REPO:-/home/huoju/leask/psql_bm25s_sae}
RUNS_ROOT=${RUNS_ROOT:-/home/huoju/leask/runs}
OFFICIAL_ROOT=${OFFICIAL_ROOT:-"$RUNS_ROOT/ii42-m190-m150-fusionnorm-strictscale-v1-official-full-corpus-gate/all-test"}
OUT_ROOT=${OUT_ROOT:-"$RUNS_ROOT/ii42-m212-natural-source-scorer-lodo-v1"}
SESSION=${SESSION:-ii42_m212_natural_source_scorer_lodo_v1}
LOG=${LOG:-/home/huoju/leask/logs/$SESSION.log}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
DATASETS=${DATASETS:-"nfcorpus scifact arguana scidocs fiqa trec-covid webis-touche2020"}

mkdir -p /home/huoju/leask/logs /home/huoju/leask/container-home
rm -rf "$OUT_ROOT"
tmux kill-session -t "$SESSION" >/dev/null 2>&1 || true
docker rm -f "$SESSION" >/dev/null 2>&1 || true

cat > "$RUNS_ROOT/m212_lodo_container.sh" <<'INNER'
#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH=/workspace/scripts

python3 -m pip install --quiet --user clearml >/dev/null 2>&1 || true

RANKINGS=""
for ds in $DATASETS; do
    path="$OFFICIAL_ROOT/$ds/eval/m110_full_corpus_rankings.jsonl"
    if [ -f "$path" ]; then
        RANKINGS="$RANKINGS --rankings $path"
    else
        echo "missing rankings: $path" >&2
    fi
done

for holdout in $DATASETS; do
    echo "==holdout=$holdout"
    rows="$OUT_ROOT/$holdout/rows"
    run="$OUT_ROOT/$holdout/scorer"
    python3 scripts/research_sae_m212_build_natural_scorer_rows.py \
        $RANKINGS \
        --output-root "$rows" \
        --candidate-k 100 \
        --eval-dataset "$holdout"
    python3 scripts/research_sae_m212_source_scorer.py \
        --train-root "$rows/train" \
        --eval-root "$rows/eval" \
        --output-dir "$run" \
        --run-name "ii42-m212-lodo-$holdout" \
        --feature-mode native \
        --label-admission-mode native \
        --steps 1800 \
        --eval-every 300 \
        --batch-size 192 \
        --hidden-dim 48 \
        --dropout 0.15 \
        --weight-decay 1.0e-3 \
        --lr 6.0e-4 \
        --loss-listwise 1.0 \
        --loss-pairwise 0.8 \
        --loss-dense-distill 0.05 \
        --temperature 0.18 \
        --clearml-project ii42_sae/M212 \
        --clearml-task-name "ii42-m212-lodo-$holdout" \
        --clearml-api-host http://100.116.110.26:8008 \
        --clearml-web-host http://100.116.110.26:8080 \
        --clearml-files-host http://100.116.110.26:8081
done

python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ['OUT_ROOT'])
rows = []
for summary in sorted(root.glob('*/scorer/source_scorer_summary.json')):
    holdout = summary.parts[-3]
    data = json.loads(summary.read_text())
    baselines = data.get('baselines', {}).get('eval', {})
    best = data.get('best_event', {})
    model = best.get('eval', {}).get('all', {}).get('model', {})
    row = {
        'best_step': best.get('step'),
        'holdout': holdout,
    }
    for key in ['bm25', 'dense', 'sae', 'bm25_sae']:
        values = baselines.get(key, {})
        row[f'{key}/hit@20'] = values.get('hit@20')
        row[f'{key}/mrr@20'] = values.get('mrr@20')
    row['scorer/hit@20'] = model.get('hit@20')
    row['scorer/mrr@20'] = model.get('mrr@20')
    rows.append(row)
print(json.dumps(rows, indent=2, sort_keys=True))
(root / 'lodo_summary.json').write_text(
    json.dumps(rows, indent=2, sort_keys=True) + '\n',
)
PY
INNER
chmod +x "$RUNS_ROOT/m212_lodo_container.sh"

uid_num=$(id -u)
gid_num=$(id -g)

tmux new-session -d -s "$SESSION" \
    "docker run --rm --name $SESSION --gpus all --ipc=host --shm-size 4g \
        --user $uid_num:$gid_num \
        -e HOME=/container-home \
        -e DATASETS='$DATASETS' \
        -e OFFICIAL_ROOT='$OFFICIAL_ROOT' \
        -e OUT_ROOT='$OUT_ROOT' \
        -v /home/huoju/leask/container-home:/container-home \
        -v /home/huoju/leask:/home/huoju/leask \
        -v $REPO:/workspace \
        -w /workspace \
        $IMAGE bash $RUNS_ROOT/m212_lodo_container.sh \
        2>&1 | tee $LOG"

echo "started $SESSION $LOG $OUT_ROOT"
