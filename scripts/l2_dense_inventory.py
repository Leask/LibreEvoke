"""Count reusable teacher inputs without reading held topics or labels."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

BAND = 'b3b8a90897269a5f47203282c76d50d6ff6ae3fc38716a53c7597bb3b97f0219'


def describe(records, limit):
    keys = []
    order = hashlib.sha256()
    ids = set()
    truncated = 0
    for row in records:
        name = row['docid']
        if not name or name in ids:
            raise ValueError('Missing or duplicate passage')
        ids.add(name)
        text = (row['title'] + '\n' + row['text']).strip()
        if not text:
            raise ValueError('Empty encoding input')
        truncated += len(text) > limit
        key = hashlib.sha256(text[:limit].encode()).digest()
        keys.append(key)
        order.update(hashlib.sha256(name.encode()).digest())
        order.update(key)
    return keys, order.hexdigest(), truncated


def partition(keys, old, added, lookup):
    """Preserve old slots, then assign new slots by first corpus occurrence."""
    prior = list(map(int, old))
    extra = list(map(int, added))
    seen = prior + extra
    if (len(set(seen)) != len(seen) or len(extra) != len(lookup)
            or any(i < 0 or i >= len(keys) for i in seen)):
        raise ValueError('Bad cache coverage')
    cache = {}
    for j, i in enumerate(prior):
        cache.setdefault(keys[i], j)
    cursor = len(prior)
    for i, slot in zip(extra, lookup, strict=True):
        if keys[i] not in cache:
            cache[keys[i]] = cursor
            cursor += 1
        if cache[keys[i]] != slot:
            raise ValueError('Inconsistent cached teacher identity')
    prior_unique = len(cache)
    fresh = []
    slots = []
    for i, key in enumerate(keys):
        if key not in cache:
            cache[key] = cursor + len(fresh)
            fresh.append(i)
        slots.append(cache[key])
    return np.array(fresh, dtype='<i8'), np.array(slots, dtype='<i8'), cursor, prior_unique


def inventory():
    from l2_fiqa_run import parent
    from l2_projection_teacher import EXPAND, WEMM, original, vectors
    from l2_teacher_panel import PREFIX, SOURCE

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('CPU only')
    start = time.monotonic()
    docs, source = parent('j6611', SOURCE)
    folder, orig = original()
    more, band = parent('w8501', BAND)
    if (band['stage'] != EXPAND or band['parent'] != WEMM
            or band['stage_source'] != SOURCE or PREFIX != 768):
        raise ValueError('Wrong teacher')
    for key in ('torch', 'transformers', 'loader', 'pins'):
        if orig[key] != band[key]:
            raise ValueError(key)
    with gzip.open(docs / 'docs.jsonl.gz', 'rb') as rows:
        keys, order, clipped = describe(map(json.loads, rows), PREFIX)
    with np.load(folder / 'scores.npz', allow_pickle=False) as base, np.load(
            more / 'nomination.npz', allow_pickle=False) as data:
        for name in ('qid', 'docid'):
            np.testing.assert_array_equal(base[name], data[name])
        old, extra = data['docid'], data['new']
        fresh, slot, cursor, unique = partition(keys, old, extra, data['lookup'])
        if (len(keys), len(old), len(extra), len(data['qid'])) != (297265, 3530, 14148, 531):
            raise ValueError('Population')
    if cursor != len(old) + band['summary']['added']:
        raise ValueError('Slot gap')
    vectors(folder, 'query', 531)
    vectors(folder, 'document', len(old))
    vectors(more, 'document', cursor - len(old))
    return dict(stage='L2.88a-cache', parent=BAND, teacher=WEMM, source=SOURCE,
                corpus=source['files']['docs.jsonl.gz'], order=order, limit=PREFIX,
                documents=len(keys), clipped=clipped, cached_ids=len(old) + len(extra),
                cached_vectors=cursor, cached_unique=unique,
                covered=int(np.count_nonzero(slot < cursor)), remaining=len(fresh),
                unique=len(set(keys)), fp32_new_bytes=len(fresh) * 4096 * 4,
                slot_sha=hashlib.sha256(slot.tobytes()).hexdigest(),
                fresh_sha=hashlib.sha256(fresh.tobytes()).hexdigest(),
                seconds=time.monotonic() - start)


if __name__ == '__main__':
    import fcntl

    from l2_fiqa_run import ROOT

    with (ROOT / 'gpu0.lock').open('r') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = inventory()
        result['script'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        print(json.dumps(result, sort_keys=True, allow_nan=False))
