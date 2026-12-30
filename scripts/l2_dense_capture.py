"""Frozen WeMM document cache fill. No query scoring or model training."""

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from l2_dense_inventory import BAND, describe, partition

STAGE = 'L2.88b-WeMM-reference'
LIMIT = 18 * 3600
GIB = 2 ** 30


def windows(n):
    if n < 4096:
        raise ValueError('Expected the full reference population')
    start = 0
    for stop in (32, 256, *range(512, n, 512), n):
        yield start, stop
        start = stop


def guard(free, available, peak, elapsed, measured, done, total):
    floor = (8 if done else 16) * GIB
    if free < floor or available < floor or peak > 22 * GIB:
        raise RuntimeError('Insufficient resource headroom')
    if elapsed >= LIMIT or (done in (256, 4096) and measured * (total - done) > LIMIT * done):
        raise RuntimeError('Time budget')


def resources(root):
    with Path('/proc/meminfo').open() as stream:
        ram = next(int(s.split()[1]) for s in stream if s.startswith('MemAvailable:'))
    return shutil.disk_usage(root).free, ram * 1024


def fitted_inputs(corpus, selected, old_ids, expected):
    with gzip.open(corpus, 'rb') as stream:
        keys, order, _ = describe(map(json.loads, stream), expected['limit'])
    fresh, slots, _, _ = partition(keys, old_ids, selected['new'], selected['lookup'])
    if (order != expected['order'] or len(fresh) != expected['remaining']
            or hashlib.sha256(fresh.tobytes()).hexdigest() != expected['fresh_sha']
            or hashlib.sha256(slots.tobytes()).hexdigest() != expected['slot_sha']):
        raise ValueError('Population changed')
    desired = np.linspace(0, len(old_ids) - 1, 8, dtype=int)
    anchors = {old_ids[i]: j for j, i in enumerate(desired)}
    ref, texts = [None] * len(anchors), []
    with gzip.open(corpus, 'rb') as stream:
        for i, line in enumerate(stream):
            if i not in anchors and (len(texts) == len(fresh) or i != fresh[len(texts)]):
                continue
            row = json.loads(line)
            text = (row['title'] + '\n' + row['text']).strip()[:expected['limit']]
            if hashlib.sha256(text.encode()).digest() != keys[i]:
                raise ValueError('Prefix changed')
            if i in anchors:
                ref[anchors[i]] = text
            else:
                texts.append(text)
    if len(texts) != len(fresh) or not all(ref):
        raise ValueError('Missing inputs')
    return texts, fresh, slots, desired, ref


def encode(encoder, texts, normalized):
    order = np.argsort([len(t) for t in texts], kind='stable')
    v = np.empty((len(texts), 4096), dtype='f4')
    for i in range(0, len(order), 4):
        batch = order[i:i + 4]
        v[batch] = normalized(encoder, [texts[j] for j in batch], 'document')
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1., rtol=0., atol=1.e-5)
    return v


def experiment(out):
    import torch
    import transformers as hf
    from l1_encode import check, digest
    from l11_encode import PINS, probe, wem
    from l2_fiqa_run import CODE, OLD, ROOT, parent
    from l2_projection_teacher import original, vectors
    from l2_teacher_dense import LOADER, PINS_SHA, normalized
    from l2_teacher_panel import SOURCE, chunk, device, progress

    start = time.monotonic()
    guard(*resources(ROOT), 0, 0, 0, 0, 1)
    ref = CODE / 'l2-88a-inventory.json'
    spec = json.loads(ref.read_bytes())
    check(digest(CODE / 'l2_dense_inventory.py') == spec['script'], 'Inventory pin')
    check(spec['parent'] == BAND and spec['source'] == SOURCE, 'Parent pins')
    check(spec['limit'] == 768 and spec['remaining'] == 279210, 'Reference population')
    base, source = original()
    check(digest(PINS) == PINS_SHA and digest(Path(wem.__code__.co_filename)) == LOADER, 'Loader')
    check(torch.__version__ == source['torch'] and hf.__version__ == source['transformers'], 'Environment')
    band, capture = parent('w8501', BAND)
    docs, roster = parent('j6611', SOURCE)
    check(capture['parent'] == spec['teacher'] and roster['files']['docs.jsonl.gz'] == spec['corpus'],
          'Cache ancestry')
    with np.load(band / 'nomination.npz', allow_pickle=False) as selected:
        old = selected['docid']
        texts, fresh, slots, ids, reftexts = fitted_inputs(docs / 'docs.jsonl.gz', selected, old, spec)
    files = {}
    chunk(out, files, 'mapping.npz', fresh=fresh, slot=slots)
    device()
    model = wem(OLD / 'text-v1/models/9B', '9B')
    witness = probe(model, 4)

    def replay(samples, target):
        one = np.vstack([normalized(model, [t], 'document') for t in samples])
        similarity = float((one.astype(float) * target).sum(1).min())
        check(similarity >= .998, 'Batch drift')
        return similarity

    anchor = replay(reftexts, vectors(base, 'document', len(old))[ids])
    print('Verified anchors', anchor, flush=True)
    ready = time.monotonic()
    times = {}
    solo = None
    for a, b in windows(len(texts)):
        values = encode(model, texts[a:b], normalized)
        if a == 0:
            solo = replay(texts[:2], values[:2])
        name = f'document-{a:06d}.npz'
        chunk(out, files, name, vectors=values, start=a, stop=b)
        progress(out, files, name, a, b)
        now = time.monotonic()
        peak = torch.cuda.max_memory_allocated()
        guard(*resources(ROOT), peak, now - start, now - ready, b, len(texts))
        if b in (32, 256, 4096, len(texts)) or b % 8192 == 0:
            times[str(b)] = now - ready
            print('Budget verified', b, 'seconds', round(now - ready, 2), 'peak', peak, flush=True)
    for name, pin in files.items():
        check(digest(out / name) == pin, 'Output changed: ' + name)
    return dict(parent=BAND, inventory=digest(ref), files=files, timings=times, loader=LOADER,
                probe=witness, pins=PINS_SHA, torch=torch.__version__, transformers=hf.__version__,
                summary=dict(ready=True, added=len(texts), ids=len(slots), anchor=anchor,
                             solo=solo, peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    from l2_fiqa_run import run
    from l2_teacher_panel import offline

    offline()
    run(STAGE, experiment, gpu=True)
