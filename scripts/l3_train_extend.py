"""Continue the authenticated document-only pilot without recomputing it."""

import json
from math import ceil
from pathlib import Path
import time

import numpy as np
import torch

from l3_supply import require
from l3_supply_run import encode, sha
from l3_train_corpus import BLOCK, TOTAL, bind, verify
from l3_train_encode import (
    COLLECTION, MULTI, ORDER, PIN, SOURCE, batch, census, digest,
    existing, marked, produce, records, setup, terminal,
)


PILOT = '8986aa6a47c63bc145dc730bc5627d3614fc2d7c812a8b2c37fa8af3e71ee309'
LIMIT = 3 * 2 ** 30


def original():
    path, trial = terminal('td3301', PILOT)
    manifest = json.loads((path / 'receipt.json').read_bytes())['code']
    for name, pin in manifest.items():
        if name != 'l3_train_run.py':
            require(digest(Path(__file__).with_name(name)) == pin, 'Pilot dependency')
    require(trial['parent'] == PIN and trial['order'] == ORDER
            and trial['corpus'] == COLLECTION and trial['source'] == SOURCE
            and trial['model'] == MULTI and trial['projected_hours'] < 36
            and trial['projected_bytes'] < LIMIT, 'Pilot admission')
    return path, trial['shard']


def review(root, summary, start, size):
    name = root / f'rows-{start:07d}.npz'
    side = name.with_suffix('.json')
    require(side.is_file() and side.resolve() == side
            and side.read_bytes() == encode(summary) + b'\n'
            and summary['start'] == start and summary['count'] == size
            and digest(name) == summary['sha256'] and name.stat().st_size == summary['bytes'],
            'Shard binding')
    with np.load(name, allow_pickle=False) as f:
        arrays = dict(f)
    verify(arrays, start, size)
    require(len(arrays['keys']) == summary['postings'], 'Posting count')
    return digest(side)


def blocks(rows):
    texts = []
    start = 0
    for i, text in rows:
        require(i == start + len(texts) and i < TOTAL, 'Document position')
        texts.append(text)
        if len(texts) == BLOCK:
            yield start, texts
            start, texts = i + 1, []
    require(start + len(texts) == TOTAL, 'Incomplete corpus')
    if texts:
        yield start, texts


@torch.no_grad()
def extend(out):
    pilot, first = original()
    review(pilot, first, 0, BLOCK)
    path = census()
    cache = existing()
    seen = set()
    model, tok = setup()
    device = torch.empty(0, device='cuda')
    started = time.monotonic()
    summaries = []
    total = 0
    rows = records(path, 0, TOTAL, COLLECTION, ORDER)
    for start, texts in blocks(rows):
        tokens = marked(tok, texts, cache, start)
        seen.update(t for t in tokens if t in cache)
        if start == 0:
            require(bind(tokens) == first['tokens'] and first['reused'] == len(seen) == 0,
                    'Pilot identity')
            part = first
        else:
            part = produce(out, start, tokens, cache,
                           lambda x: batch(model, 'document', x, device))
        total += part['bytes']
        require(total < LIMIT and torch.cuda.max_memory_allocated() < 20 * 2 ** 30,
                'Encoder budget')
        summaries.append(part)
        if len(summaries) <= 3 or len(summaries) % 8 == 0 or start + len(texts) == TOTAL:
            print('Verified', start + len(texts), 'prior', len(seen), 'elapsed',
                  round(time.monotonic() - started, 2), 'bytes', total,
                  'peak_cuda', torch.cuda.max_memory_allocated(), flush=True)
    require(len(summaries) == ceil(TOTAL / BLOCK) and seen == cache.keys(), 'Parent coverage')
    marks = [review(out if i else pilot, shard, i * BLOCK, min(BLOCK, TOTAL - i * BLOCK))
             for i, shard in enumerate(summaries)]
    require(original()[1] == first and census() == path, 'Source drift')
    return dict(pilot=PILOT, model=MULTI, source=SOURCE, parent=PIN,
                corpus=COLLECTION, order=ORDER, bytes=total, docs=TOTAL,
                restored=len(seen), peak_cuda=torch.cuda.max_memory_allocated(),
                postings=sum(x['postings'] for x in summaries),
                encoded=sum(x['fresh'] for x in summaries),
                reused=sum(x['reused'] for x in summaries),
                manifests=marks, stream=sha(encode(marks)))
