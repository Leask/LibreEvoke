#!/usr/bin/env bash

set -euo pipefail

REPO=${REPO:-/home/huoju/leask/m1000/psql_bm25s_sae_m1000}
RUN=${RUN:-/home/huoju/leask/runs/ii42-m1000-official-unified-v1}
BEIR=${BEIR:-/home/huoju/leask/data/beir_official}
MAT=${MAT:-/home/huoju/leask/runs/m150-beir-full-pplx}
ALL_TEST_MAT=${ALL_TEST_MAT:-/home/huoju/leask/runs/ii42-m160a-next-beir-b2-broad-step12000-local-v1/all-test}
CKPT=${CKPT:-/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt}
IMAGE=${IMAGE:-nvcr.io/nvidia/pytorch:26.03-py3}
DATASETS=${DATASETS:-nfcorpus scifact fiqa}
PPLX_MODEL_ID=${PPLX_MODEL_ID:-perplexity-ai/pplx-embed-v1-0.6B}

mkdir -p "$RUN"

for DATASET in $DATASETS; do
    WORK="$RUN/all-test/$DATASET"
    mkdir -p "$WORK"

    python3 "$REPO/scripts/research_sae_prepare_official_beir_dataset.py" \
        --beir-root "$BEIR" \
        --dataset "$DATASET" \
        --output-root "$WORK" \
        --split-name all-test \
        --qrel-doc-id-prefix "beir15:$DATASET:d:" \
        --qrel-query-id-prefix "beir15:$DATASET:q:"

    ln -sf "$MAT/$DATASET/documents.jsonl" "$WORK/documents.jsonl"
    QUERY_SOURCE="$MAT/$DATASET/queries.jsonl"
    if [ -f "$ALL_TEST_MAT/$DATASET/queries.jsonl" ]; then
        QUERY_SOURCE="$ALL_TEST_MAT/$DATASET/queries.jsonl"
    fi
    ln -sf "$QUERY_SOURCE" "$WORK/queries.jsonl"

    MISSING_QUERY_COUNT=$(
        DATASET="$DATASET" WORK="$WORK" python3 - <<'PY'
import json
import os
from pathlib import Path

dataset = os.environ['DATASET']
work = Path(os.environ['WORK'])
qrels = json.loads((work / 'quality_qrels.json').read_text())
query_ids = {
    f"beir15:{dataset}:q:{str(json.loads(line)['id']).split(':q:')[-1]}"
    for line in (work / 'queries.jsonl').open(encoding='utf-8')
}
missing = sorted(set(qrels) - query_ids)
print(len(missing))
PY
    )

    if [ "$MISSING_QUERY_COUNT" != "0" ]; then
        echo "materializing $MISSING_QUERY_COUNT query embeddings for $DATASET"
        rm -f "$WORK/queries.jsonl"
        docker run --rm --gpus all --ipc=host \
            -e HF_HOME=/home/huoju/leask/hf-cache \
            -e HF_HUB_CACHE=/home/huoju/leask/hf-cache/hub \
            -v /home/huoju/leask:/home/huoju/leask \
            -w "$REPO" \
            "$IMAGE" \
            bash -lc "
set -euo pipefail
export M1000_REPO='$REPO'
export M1000_PYDEPS=/home/huoju/leask/m1000/pydeps
export M1000_INPUT='$WORK/queries.input.jsonl'
export M1000_OUTPUT='$WORK/queries.jsonl'
export M1000_MODEL_ID='$PPLX_MODEL_ID'
python3 - <<'PY'
import os
import sys

# Load container torch first. The legacy pydeps directory contains a torch
# wheel that does not match this container's torchvision build.
import torch  # noqa: F401

repo = os.environ['M1000_REPO']
sys.path.insert(0, repo + '/scripts')
sys.path.append(os.environ['M1000_PYDEPS'])

from research_sae_m130_st_embed_jsonl import main

sys.argv = [
    'research_sae_m130_st_embed_jsonl.py',
    '--input', os.environ['M1000_INPUT'],
    '--output', os.environ['M1000_OUTPUT'],
    '--model-id', os.environ['M1000_MODEL_ID'],
    '--batch-size', '64',
    '--device', 'cuda',
    '--trust-remote-code',
    '--resume',
    '--progress-every', '100',
]
raise SystemExit(main())
PY
"
    fi

    DATASET="$DATASET" WORK="$WORK" python3 - <<'PY'
import json
import os
from pathlib import Path

dataset = os.environ['DATASET']
work = Path(os.environ['WORK'])
qrels = json.loads((work / 'quality_qrels.json').read_text())
query_ids = {
    f"beir15:{dataset}:q:{str(json.loads(line)['id']).split(':q:')[-1]}"
    for line in (work / 'queries.jsonl').open(encoding='utf-8')
}
missing = sorted(set(qrels) - query_ids)
if missing:
    raise SystemExit(
        f'missing query embeddings for {dataset}: '
        f'{len(missing)} missing, first={missing[:5]}',
    )
for name in ('documents.jsonl', 'queries.jsonl'):
    path = work / name
    first = json.loads(path.open(encoding='utf-8').readline())
    dim = len(first.get('embedding', []))
    if dim != 1024:
        raise SystemExit(f'{path} dim {dim} != 1024')
print(
    'validated',
    dataset,
    'qrels',
    len(qrels),
    'queries',
    len(query_ids),
    flush=True,
)
PY

    docker run --rm --gpus all --ipc=host \
        -v /home/huoju/leask:/home/huoju/leask \
        -w "$REPO" \
        "$IMAGE" \
        bash -lc "
set -euo pipefail
export PYTHONPATH=$REPO/scripts:/home/huoju/leask/diffsae-codex/src
python3 scripts/research_sae_m1000_unified_posting_surface.py \
    --dataset '$DATASET' \
    --dataset-root '$WORK' \
    --qrels-path '$WORK/quality_qrels.json' \
    --checkpoint '$CKPT' \
    --output-json '$RUN/${DATASET}_official_unified_m1000_v1.json' \
    --doc-active-k 8 --doc-active-k 64 \
    --query-active-k 80 \
    --sae-df-max-ratio 0 \
    --sae-df-max-ratio 0.1 \
    --sae-df-max-ratio 0.25 \
    --sae-scale 0.5 --sae-scale 1.0 --sae-scale 2.0 \
    --device cuda \
    --doc-batch-size 8192 \
    --encode-batch-size 1024
" >"$RUN/${DATASET}_official_unified_m1000_v1.log" 2>&1

    echo "done $DATASET"
done
