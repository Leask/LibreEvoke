"""Finish e2201 on CPU without re-running inference or changing failed outputs."""

import argparse
import fcntl
import os
from hashlib import sha256
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_evidence import augment, decide
from l2_evidence_run import prepare
from l2_probe_run import read, SOURCE
import l2_screen as base

PARENT = base.ROOT / 'results/e2201'
LOCK = '2aa62bc21a2ee0411df959f9791a1223fc2daf9535a722b2853fa5335f685ce4'
FAILURE = '8849d1e233bd60fdb05d81d447593ba634592a0ee5e455837fbbeba545653a2f'
SHARDS = 'c58440a62f35161e3f35cbdc6df9e4ebba743814b1c07e0d9da98a47820274b2'


def run():
    check(digest(PARENT / 'failure.json') == FAILURE and not (PARENT / 'done.json').exists()
          and digest(PARENT / 'lock.json') == LOCK, 'Unexpected parent')
    lock = read(PARENT / 'lock.json')
    orig = base.ROOT / 'code/e2201'
    for name, value in lock['config']['code'].items():
        if name.startswith('l1'):
            continue
        check(digest(orig / name) == value, 'Original program')
        if name not in ('l2_evidence.py', 'test_l2_evidence.py'):
            check(digest(base.CODE / name) == value, 'Unrelated drift')
    old = (orig / 'l2_evidence.py').read_text()
    new = (base.CODE / 'l2_evidence.py').read_text()
    check(old.partition('def decompose')[0] == new.partition('def decompose')[0] and
          old.partition('def decide')[2] == new.partition('def decide')[2], 'Protocol drift')
    files = {p.name: digest(p) for p in sorted(PARENT.glob('scores-*.npz'))}
    check(len(files) == 13 and sha256(''.join(files.values()).encode()).hexdigest() == SHARDS, 'Shard drift')
    rows, _, baseline, inputs, grade = prepare()
    sizes = np.array([b - a for i, a, b in rows])
    check(rows == lock['training'] and digest(SOURCE / 'jp.npz') == lock['teacher'], 'Inputs')
    prefixes, counts, start = [], [], 0
    values = {k: [] for k in ('Own', 'Blank', 'Swap')}
    for i in range(0, len(rows), 32):
        stop = min(i + 32, len(rows))
        end = start + int(sizes[i:stop].sum())
        part = [v[start:end] for v in inputs]
        # Rebuild request IDs, not logits. Each repeated request must have one score.
        def ids(qs, docs):
            return np.arange(1, len(docs) + 1)

        slots, info = augment(ids, *part)
        counts.append(dict(lists=stop, end=end, **info))
        name = f'scores-{stop:04d}.npz'
        check(digest(PARENT / name) == files[name], 'Shard changed')
        with np.load(PARENT / name, allow_pickle=False) as f:
            check(set(f.files) == set(values), 'Broken block')
            seen = {}
            for k in values:
                z = f[k]
                check(z.shape == (end - start,) and np.isfinite(z).all(), 'Invalid scores')
                for j, text in enumerate(part[2]):
                    idx = slots[k][j]
                    if text:
                        check(seen.setdefault(idx, z[j]) == z[j], 'Reused request')
                    else:
                        check(z[j] == idx, 'Unexpected blank change')
                values[k].append(z)
            check(len(seen) == info['calls'], 'Missing calls')
        if stop in lock['stages']:
            prefixes.append(dict(lists=stop, count=end, verified=len(counts)))
        start = end
    check(end == 7055 and sum(c['calls'] for c in counts) == 16645, 'Incomplete')
    full = {k: np.concatenate(v) for k, v in values.items()}
    return dict(**decide({**baseline, **full}, grade, sizes), files=files, counts=counts,
                prefixes=prefixes, lock=LOCK, parent='e2201', failure=FAILURE, shard_digest=SHARDS,
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            record = run()
            base.save(out / 'receipt.json', dict(**record, elapsed=time.monotonic() - start))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
