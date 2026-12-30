"""Ablate privileged dyads and competitor identities separately."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l127_router import match
from l133_run import dense_tables, partition
from l135_run import breakdown, polarity
from l141_mining import ARMS, SEED, mine, nearest, update

PARENT = '25bfe8dd24e8cce48c557935fc7d1c652f74a39fca832a2b042df8b74d060ad0'


def config():
    files = ['l1-41-mining.md', 'l141_mining.py', 'l141_run.py', 'test_l141.py']
    check(digest(Path('../interaction-v140/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def privileged(rect, keys, qi, di, block):
    products = np.sort(np.searchsorted(di, keys[rect[:, :2], 1]), axis=1)
    pairs = np.sort(np.searchsorted(qi, keys[rect[:, ::2], 0]), axis=1)
    items = np.repeat(pairs, 2, axis=0)
    anchors, peers = products.ravel(), products[:, ::-1].ravel()
    rng = np.random.default_rng(SEED + block)
    order = np.lexsort((rng.random(len(anchors)), anchors))
    all_ids, i = np.unique(anchors[order], return_index=True)
    check(np.array_equal(all_ids, np.arange(len(di))), 'Incomplete')
    return peers[order[i]], items[order[i]]


def run(small):
    db = prepare()
    with chdir('../exchange-v115'):
        src, f, raw, docs, lex = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    index = np.unique(db['dual'])
    keys = pairs[index]
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Key drift')
    folds = db['block'][index]
    links = db['links'][db['group'][index]]
    _, matrix = dense_tables(keys)
    scores = {k: np.full(len(pairs), np.nan) for k in ARMS}
    scores['frozen'] = db['sem'] + db['bm']
    qi = np.unique(keys[:, 0])
    q = src[0][0][qi].astype(float)
    totals = {k: np.zeros(5, int) for k in ARMS}
    for block in ([1] if small else np.unique(folds)):
        probes, di = partition(keys, folds, links, block)
        bank = np.searchsorted(qi, probes)
        d = docs[di].astype(float)
        peer = nearest(d)
        teacher = np.vstack([matrix(qi[j:j + 64], di) for j in range(0, len(qi), 64)])
        lexical = (src[2][0][qi].astype(float) @ lex[di].astype(float).T).toarray()
        s = (q @ d.T).toarray() + lexical * float(f['alpha'])
        main = mine(teacher, bank, peer)
        check(np.isin(main, bank).all(), 'Held query in primary')
        rect = db['dual'][db['block'][db['dual'][:, 0]] == block]
        h, actual = privileged(rect, pairs, qi, di, block)
        cases = dict(learned=(peer, main), scrambled=(peer, main),
                     peer=(h, mine(teacher, bank, h)), query=(peer, actual), both=(h, actual),
                     student=(peer, mine(s, bank, peer)),
                     transductive=(peer, mine(teacher, np.arange(len(qi)), peer)))
        held = index[folds == block]
        test = np.column_stack([np.searchsorted(qi, pairs[held, 0]),
                                np.searchsorted(di, pairs[held, 1])])
        rng = np.random.default_rng(SEED + 10 + block)
        ties = rng.random((len(di), np.diff(d.indptr).max()))
        for k, (j, ij) in cases.items():
            flip = rng.choice([-1., 1.], len(di)) if k == 'scrambled' else 1.
            t = s if k == 'student' else teacher
            model, active, moved = update(q, d, s, t, ij, j, ties, flip)
            scores[k][held] = match(q, model, test) + db['bm'][held]
            totals[k] += [len(j), active, moved, int((j == h).sum()),
                          int((ij == actual).all(1).sum())]
        print(block, totals['learned'])
    ix = db['dual']
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    g = db['group'][ix[:, 0]]
    m = {k: margins(v, ix) for k, v in scores.items()}
    base = polarity(m['frozen'])
    detail = {k: breakdown(polarity(v), base, g, db['links']) for k, v in m.items()}
    result = compare(m, g, db['links'], True)
    check(result['arms']['frozen']['wins'] == (98 if small else 3040), 'Reference drift')
    print({k: round(v['mean'] * 100, 4) for k, v in result['arms'].items()})
    return dict(dual=result, stats={k: v.tolist() for k, v in totals.items()},
                detail=detail)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.41 Information removal',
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
