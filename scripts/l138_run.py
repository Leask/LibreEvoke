"""Index-time teacher targets relative to a query's front-of-list competitors."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l133_run import dense_tables, partition
from l135_run import breakdown, polarity
from l136_imprint import SEED
from l137_run import agreement
from l138_frontier import ARMS, calibration, fit_doc

PARENT = 'd1eb2318d997af3d08ce78ac0eaceffeb579954c0f6065dee082b47eb747373b'


def config():
    files = ['l1-38-frontier.md', 'l138_frontier.py', 'l138_run.py', 'test_l138.py']
    check(digest(Path('../transpose-v137/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def background(pool, block, held):
    ids = np.random.default_rng(13801 + block).permutation(pool)[:1024]
    check(not np.intersect1d(ids, held).size, 'Crossing reference')
    return ids


def train(q, d, bm, matrix, probes, di, pool, block):
    rng = np.random.default_rng(SEED + block)
    use = np.ones(len(probes), bool)
    use[rng.permutation(len(use))[:len(use) // 5]] = False
    active = probes[use]
    perm = rng.permutation(len(active))
    bank = q[active]
    ref = background(pool, block, di)

    def responses(ids):
        return (bank @ d[ids].T).toarray() + bm(active, ids), matrix(active, ids)

    samples = responses(ref)
    profiles = {k: [calibration(v, k == 'broad') for v in samples] for k in ['learned', 'broad']}
    fitted = {k: [] for k in ARMS}
    for i in range(0, len(di), 32):
        ids = di[i:i + 32]
        s, t = responses(ids)
        delta = fit_doc(bank, d[ids], s, t, profiles, perm, rng)
        for k in ARMS:
            fitted[k].append(delta[k])
    tables = {'frozen': d[di]}
    for k in ARMS:
        x = d[di].copy()
        x.data += np.concatenate(fitted[k])
        check((x.data > 0.).all(), 'Empty atom')
        tables[k] = x
    return tables, [int(block), len(ref), len(active), len(di)]


def run(small):
    db = prepare()
    with chdir('../exchange-v115'):
        src, f, raw, doc, lex = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    index = np.unique(db['dual'])
    keys = pairs[index]
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Key drift')
    folds = db['block'][index]
    links = db['links'][db['group'][index]]
    targets, matrix = dense_tables(keys)
    q, d = src[0][0].astype(float), doc.astype(float)

    def bm(a, b):
        return (src[2][0][a].astype(float) @ lex[b].astype(float).T).toarray() * float(f['alpha'])

    scores = {k: np.full(len(pairs), np.nan) for k in ('frozen', *ARMS)}
    teacher = np.full(len(pairs), np.nan)
    teacher[index] = targets
    metrics = {k: np.zeros(2) for k in scores}
    stats = []
    n = 0
    for block in ([1] if small else np.unique(folds)):
        probes, di = partition(keys, folds, links, block)
        pool = np.unique(keys[folds != block, 1])
        tables, info = train(q, d, bm, matrix, probes, di, pool, block)
        held = index[folds == block]
        rows = np.unique(pairs[held, 0])
        n += len(rows)
        for i in range(0, len(rows), 32):
            ids = rows[i:i + 32]
            t = matrix(ids, di)
            lx = bm(ids, di)
            ix = held[np.isin(pairs[held, 0], ids)]
            r, c = pairs[ix].T
            at = np.searchsorted(ids, r), np.searchsorted(di, c)
            for k, model in tables.items():
                v = (q[ids] @ model.T).toarray() + lx
                scores[k][ix] = v[at]
                metrics[k] += agreement(t, v)
        print(info)
        stats.append(info)

    ix = db['dual']
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    g = db['group'][ix[:, 0]]
    m = {k: margins(v, ix) for k, v in scores.items()}
    base = polarity(m['frozen'])
    detail = {k: breakdown(polarity(v), base, g, db['links']) for k, v in m.items()}
    result = compare(m, g, db['links'], True)
    check(result['arms']['frozen']['wins'] == (98 if small else 3040), 'Reference drift')
    probes = {k: (v / n).tolist() for k, v in metrics.items()}
    agree = {k: int(((v * margins(teacher, ix)) > 0.).all(1).sum()) for k, v in m.items()}
    if not small:
        check(agree['frozen'] == 7617 and n == 2164, 'Coverage drift')
    print(probes, agree)
    print({k: round(v['mean'] * 100, 4) for k, v in result['arms'].items()})
    return dict(dual=result, stats=stats, response=probes, detail=detail, agree=agree)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.38 Frontier distillation',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'response'):
            for key, stats in report['dual']['arms'].items():
                value = stats['mean'] if name == 'dual' else report['response'][key][1]
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
