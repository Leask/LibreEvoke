"""WeMM title-only FIT witness, no scoring on old or new confirmation data."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l11_encode import PINS, probe, wem
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l110_fresh import fingerprint
from l123_run import compare, margins, prepare
from l126_witness import texts
from l127_run import witness

PARENT = '953f3db0e7665938a21b9f6e7a6f8ed8aec7dd72366e2415892f6c5e5e4e3641'
LOADER = 'a52c7d4710691e9c4cf1920e79889d7d94a7d40e9c2517caca0885c1dc872b3c'
PIN_SHA = 'ee36e27f5fca0f9601494109d606bd1f3a545961a9b398e235cc9e306bab60fb'
BATCH = 8
CHUNK = 512


def setup():
    check(digest(Path('../budget-v130/results/fit.json')) == PARENT, 'Parent drift')
    check(digest(PINS) == PIN_SHA and digest(Path(wem.__code__.co_filename)) == LOADER, 'Loader')
    files = ['l1-31-dense.md', 'l131_dense.py', 'test_l131.py']
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, model='9B', loader=LOADER, pins=PIN_SHA, batch=BATCH)


def units(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    check(np.isfinite(n).all() and (n > 0.).all(), 'Unusable embedding')
    return x / n


def stages(db, pairs, level):
    edge = db['dual']
    first = edge[db['block'][edge[:, 0]] == 1]
    sets = [first, edge, db['ordinary']]
    out = []
    for i, ids in enumerate(sets[:level + 1]):
        values = []
        for side in range(2):
            unique = np.unique(pairs[ids.ravel(), side])
            for previous in out:
                unique = np.setdiff1d(unique, previous[side])
            values.append(unique)
        out.append(values)
    return out


def part(encoder, docs, role, ids):
    rows = [docs[j] for j in ids]
    order = np.argsort(list(map(len, rows)), kind='stable')
    encoded = []
    for i in range(0, len(order), BATCH):
        pos = order[i:i + BATCH]
        encoded.append(encoder([rows[k] for k in pos], role))
    x = units(np.vstack(encoded)[np.argsort(order)])
    check(x.shape == (len(ids), 4096), 'Wrong dimension')
    return x


def embeddings(encoder, panels, source):
    files = {}
    tables = []
    for j, role in enumerate(['query', 'document']):
        values = np.zeros((len(source[j]), 4096), 'f')
        seen = np.zeros(len(values), bool)
        for level, panel in enumerate(panels):
            items = panel[j]
            for offset in range(0, len(items), CHUNK):
                name = f'{role}-{level}-{offset:05d}'
                dest = DATA / (name + '.npz')
                ids = items[offset:offset + CHUNK]
                check(not seen[ids].any(), 'Repeated row')
                keys = fingerprint(ids.tolist())
                if not dest.exists():
                    check(level == len(panels) - 1 and not (OUT / (name + '.json')).exists(),
                          'Missing earlier shard')
                    start = time.monotonic()
                    x = part(encoder, source[j], role, ids)
                    with dest.open('xb') as stream:
                        np.savez(stream, ids=ids, x=x)
                    bind(OUT / (name + '.json'), dict(sha=digest(dest), keys=keys, n=len(ids),
                                                      seconds=time.monotonic() - start))
                info = receipt(name)
                check(info['sha'] == digest(dest) and info['keys'] == keys, 'Shard drift')
                with np.load(dest, allow_pickle=False) as data:
                    check(np.array_equal(ids, data['ids']), 'Index shift')
                    values[ids] = data['x']
                seen[ids] = True
                files[name] = digest(OUT / (name + '.json'))
                print(name, len(ids), round(info['seconds'], 2))
        tables.append(values)
    return tables, files


def cosine(q, d, pairs):
    out = np.empty(len(pairs))
    for pos in range(0, len(out), 256):
        i, j = pairs[pos:pos + 256].T
        a, b = q[i].astype(float), d[j].astype(float)
        for x in (a, b):
            check(np.allclose(np.linalg.norm(x, axis=1), 1., atol=1.e-6), 'Missing endpoint')
        out[pos:pos + len(i)] = np.einsum('ij,ij->i', a, b)
    return out


def evaluate(db, pairs, tables, qwen, step):
    key = 'ordinary' if step == 2 else 'dual'
    ix = db[key]
    if step == 0:
        ix = ix[db['block'][ix[:, 0]] == 1]
    ids = np.unique(ix)
    score = np.full(len(pairs), np.nan)
    score[ids] = cosine(*tables, pairs[ids])
    m = dict(frozen=margins(db['sem'] + db['bm'], ix), qwen=margins(qwen, ix),
             learned=margins(score, ix))
    group = db['group'][ix[:, 0]]
    result = compare(m, group, db['links'], key == 'dual')
    win = {k: (v > 0.).all(1) for k, v in m.items()}
    result['novel'] = int((win['learned'] & ~win['frozen'] & ~win['qwen']).sum())
    result['single'] = {k: int((v > 0.).sum()) for k, v in m.items()}
    if step:
        expected = [3040, 3342] if step == 1 else [320852, 338434]
        check([int(win[k].sum()) for k in ('frozen', 'qwen')] == expected, 'Reference drift')
    print(key, result['n'], result['novel'], {k: a['mean'] for k, a in result['arms'].items()})
    return result


def check_full():
    stats = receipt('dual')['scores']['arms']['learned']['frozen']
    check(stats['component']['mean'] > .01 and stats['pooled'] > 0. and stats['outside'] > 0.,
          'Do not expand')


def main():
    parser = argparse.ArgumentParser()
    modes = ['smoke', 'dual', 'ordinary']
    parser.add_argument('mode', choices=modes)
    mode = parser.parse_args().mode
    step = modes.index(mode)
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    if step == 2:
        check_full()
    idle()
    config = setup()
    db = prepare()
    pairs, query, doc = texts(db)
    qwen = witness(db, pairs)
    config.update(keys=fingerprint(pairs.tolist()))
    bind(OUT / 'lock.json', config)
    lock = digest(OUT / 'lock.json')
    if step:
        check(receipt(modes[step - 1])['lock'] == lock, 'Previous run')
    panels = stages(db, pairs, step)
    print('new endpoints', list(map(len, panels[-1])))
    idle()
    check(torch.cuda.mem_get_info()[0] > 21 * 2**30, 'GPU busy')
    encoder = wem(Path('../text-v1/models/9B'), '9B')
    stability = probe(encoder, BATCH)
    print(stability)
    tables, files = embeddings(encoder, panels, [query, doc])
    scores = evaluate(db, pairs, tables, qwen, step)
    info = dict(files=files, scores=scores, lock=lock, probe=stability,
                peak=torch.cuda.max_memory_allocated())
    if step:
        info['previous'] = digest(OUT / (modes[step - 1] + '.json'))
    if step == 1:
        from clearml import Task

        Task.set_offline(True)
        task = Task.init(project_name='LibEvoke/L1', task_name='L1.31 Dense witness',
                         auto_connect_frameworks=False, auto_connect_arg_parser=False,
                         auto_resource_monitoring=False, reuse_last_task_id=False)
        expected = {}
        try:
            task.connect(config)
            for arm, entry in scores['arms'].items():
                expected['dual-' + arm] = [entry['mean']]
                task.get_logger().report_scalar('dual', arm, entry['mean'], iteration=0)
        finally:
            task.close()
        info['trace'] = verify_trace(dict(losses=expected))
    bind(dest, info)


if __name__ == '__main__':
    main()
