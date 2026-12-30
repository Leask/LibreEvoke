"""Cross-fit title probes and measure lexical polarity without query-time mining."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import compare, margins, prepare
from l126_witness import texts
from l135_run import breakdown, polarity
from l141_mining import nearest
from l143_phrases import NAMES, SEED, features, labels, select, tokens, train

PARENT = '82539f7a33f822202e4fd2b625dc6b65114c0ac2a717c69a6befb326e680d3b1'


def config():
    files = ['l1-43-phrases.md', 'l143_phrases.py', 'l143_run.py', 'test_l143.py']
    check(digest(Path('../exposure-v142/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def dataset(db):
    keys, questions, titles = texts(db)
    ix = db['dual']
    pool, inv = np.unique(keys[ix, 1], return_inverse=True)
    inv = inv.reshape(ix.shape)
    docs = [tokens(titles[i]) for i in pool]
    query = {i: set(tokens(questions[i])) for i in np.unique(keys[ix, 0])}
    edge = np.column_stack([keys[ix[:, ::2], 0], inv[:, :2]])
    fold = np.full(len(pool), -1)
    fold[inv] = db['block'][ix]
    check(np.array_equal(fold[inv], db['block'][ix]), 'Shared product')
    peers = np.empty(len(pool), int)
    for k in np.unique(fold):
        side = np.flatnonzero(fold == k)
        peers[side] = side[nearest(db['docs'][pool[side]].astype(float))]
    return keys, pool, docs, query, edge, fold, peers


def sketches(data, block):
    _, pool, docs, query, edge, fold, peers = data
    held = fold == block
    mask = held[edge[:, 2]]
    check(np.array_equal(mask, held[edge[:, 3]]), 'Pair crossing')
    pairs = edge[~mask]
    check(not np.intersect1d(pairs[:, :2], edge[mask, :2]).size, 'Query crossing')
    df = Counter(w for i in np.flatnonzero(~held) for w in set(docs[i]))
    n = int((~held).sum())
    rows = [features(t, docs[p], df, n) for t, p in zip(docs, peers)]
    dyads, key = np.unique(np.sort(pairs[:, :2], axis=1), axis=0, return_inverse=True)
    rng = np.random.default_rng(SEED + block)
    swap = rng.integers(0, 2, len(dyads))[key].astype(bool)
    random = pairs.copy()
    random[swap, :2] = pairs[swap, 1::-1]
    w = {k: train(rows, labels(docs, query, e), ~held) for k, e in
         [('learned', pairs), ('flipped', random)]}
    return {pool[i]: select(docs[i], rows[i], w, rng) for i in np.flatnonzero(held)}, w


def run(small):
    db = prepare()
    data = dataset(db)
    keys, _, _, q, _, fold, _ = data
    ix = db['dual']
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    probes, weights = {}, {}
    for block in ([1] if small else np.unique(fold)):
        add, w = sketches(data, block)
        check(not probes.keys() & add.keys(), 'Duplicate document')
        probes.update(add)
        weights[str(block)] = {k: v.tolist() for k, v in w.items()}
    g = db['group'][ix[:, 0]]
    detail, m = {}, {}
    for name in NAMES:
        score = np.zeros(len(keys))
        for loc in np.unique(ix):
            a, b = keys[loc]
            score[loc] = len(q[a].intersection(probes[b][name]))
        v = margins(score, ix)
        m['frozen' if name == 'prefix' else name] = v
        detail[name] = dict(positive=int((v > 0).sum()), negative=int((v < 0).sum()),
                            contrast=int(np.sign(v.sum(1)).sum()))
    result = compare(m, g, db['links'], True)
    ref = polarity(m['frozen'])
    measure = {k: breakdown(polarity(v), ref, g, db['links']) for k, v in m.items()}
    print({k: v['counts'] for k, v in measure.items()})
    return dict(dual=result, detail=measure, lexical=detail, weights=weights, docs=len(probes))


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.43 Phrase selection',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'polar'):
            for key, stats in report['dual']['arms'].items():
                value = stats['mean'] if name == 'dual' else report['detail'][key]['polar']['mean']
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
