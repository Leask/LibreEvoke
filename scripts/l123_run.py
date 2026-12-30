"""Small-block smoke and full linked cross-fit on the historical FIT only."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l111_eval import interval
from l115_run import inputs
from l118_gap import ordinary
from l118_run import verified
from l123_bias import LIMIT, REG, calibrate, components, quantize, shape, train

PARENT = '8436517e2471fc1053b4017bc06193e4d7a2ea36e10c0e5256205bf52091deed'


def config():
    names = ['l1-23-bias.md', 'l123_bias.py', 'l123_run.py']
    check(digest(Path('../transfer-v122/results/peers.json')) == PARENT, 'Parent drift')
    return dict(files={name: digest(Path(__file__).with_name(name)) for name in names},
                seed=12310, regularizer=REG, limit=LIMIT, parent=PARENT)


def universe(rows, edge):
    # L1.13 filtered extra supervision, not the original reversal panel.
    q = edge[:, [0, 0, 1, 1]]
    d = edge[:, [2, 3, 3, 2]]
    original = np.column_stack([q.ravel(), d.ravel()])
    return np.unique(np.vstack([rows[:, :2].astype(int), original]), axis=0), q, d


def prepare():
    with chdir('../step-v117'):
        f = verified()
    with chdir('../exchange-v115'):
        src, fit, db, docs, lexical = inputs()
    check(np.array_equal(f['q'], fit['strength']), 'Query mismatch')
    check(np.array_equal(docs.data, docs.data.astype('e')), 'Source FP16')
    query = src[0][0]
    edge = db['edges'].astype(int)
    questions, q, d = universe(db['rows'], edge)
    keys = questions[:, 0] * len(db['family']) + questions[:, 1]
    key, order = np.unique(keys, return_index=True)
    check(len(order) == len(questions), 'Repeated pair')

    def locate(a, b):
        v = a * len(db['family']) + b
        ix = np.searchsorted(key, v)
        check(np.array_equal(key[ix], v), 'Unknown judgment')
        return order[ix]

    dual = locate(q, d)
    pairs = db['pairs'][ordinary(db)].astype(int)
    gen = locate(pairs[:, :1], pairs[:, 1:])
    qr = np.searchsorted(f['ids'], questions[:, 0])
    check(np.array_equal(f['ids'][qr], questions[:, 0]), 'Non-FIT query')
    groups = f['group'][qr]
    folds = f['block'][qr]
    check((folds[dual] == folds[dual[:, :1]]).all() and (folds[gen] == folds[gen[:, :1]]).all(),
          'Group mismatch')
    for k in np.unique(folds):
        family = db['family'][questions[:, 1]]
        check(not np.intersect1d(family[folds == k], family[folds != k]).size, 'Family crossing')

    def scores(left, right):
        out = []
        for i in range(0, len(questions), 2048):
            a, b = questions[i:i + 2048].T
            product = left[a].astype(float).multiply(right[b].astype(float))
            out.append(np.asarray(product.sum(1)).ravel())
        return np.concatenate(out)

    bm = scores(src[2][0], lexical) * float(f['alpha'])
    sem = scores(query, docs)
    check(np.allclose(margins(sem, dual), f['sem'], atol=2.e-6), 'Semantic score drift')
    check(np.allclose(margins(bm, dual), f['lex'] * f['alpha'], atol=2.e-6), 'BM25 drift')
    check(np.array_equal(margins(sem + bm, dual) > 0, f['sem'] + f['alpha'] * f['lex'] > 0),
          'Strict replay drift')
    return dict(block=folds, group=groups, links=f['links'], products=edge[:, 2:], docs=docs,
                ids=questions[:, 1], sem=sem, bm=bm, dual=dual, ordinary=gen,
                recompute=lambda x: scores(query, quantize(docs, x)))


def margins(scores, index):
    return scores[index[:, ::2]] - scores[index[:, 1::2]]


def compare(m, group, links, joint):
    keep, ix = np.unique(group, return_inverse=True)
    counts = np.bincount(ix)
    wins = {k: (v > 0).all(1) for k, v in m.items()}
    by = {k: np.bincount(ix, h) / counts for k, h in wins.items()}
    _, cluster = np.unique(links[keep], return_inverse=True)
    size = np.bincount(cluster)
    out = {}
    for k, value in by.items():
        row = dict(mean=float(value.mean()), wins=int(wins[k].sum()))
        for ref in by if k == 'learned' else ['frozen']:
            if ref == k:
                continue
            change = value - by[ref]
            linked = np.bincount(cluster, change) / size
            row[ref] = dict(component=interval(change), linked=interval(linked),
                            outside=float(change[cluster != size.argmax()].mean()),
                            pooled=float(wins[k].mean() - wins[ref].mean()),
                            save=int((wins[k] & ~wins[ref]).sum()), harm=int((~wins[k] & wins[ref]).sum()))
        if joint:
            c, bias = components(m[k])
            row['positive_contrast'] = int((c > 0).sum())
            row['absolute_bias'] = float(np.abs(bias).mean())
            row['contrast'] = float(c.mean())
            row['common_errors'] = int(((c > 0) & ~wins[k]).sum())
        out[k] = row
    return dict(n=len(ix), groups=len(keep), linked=len(size), arms=out)


def run(small):
    db = prepare()
    f = db['block']
    dual = db['dual']
    block = f[dual[:, 0]]
    group = db['group'][dual[:, 0]]
    sem, bm = db['sem'], db['bm']
    stats = shape(db['docs'])
    base = margins(sem + bm, dual)
    avg = sem[dual].mean(1)
    scale, params = {}, {}
    global_bm = np.ones_like(bm)
    use = [1] if small else list(range(5))
    for i in use:
        held = np.unique(db['ids'][f == i])
        result, param = train(stats, db['products'], base, avg, group, block != i, held, 12310 + i)
        for name, values in result.items():
            scale.setdefault(name, np.zeros(len(stats)))[held] = values
        alpha = calibrate(margins(sem, dual), margins(bm, dual), group, block != i)
        global_bm[f == i] = alpha
        params[str(i)] = dict(param, lexical=alpha)
    scores = dict(frozen=sem + bm, fusion=sem + global_bm * bm)
    scores.update({k: db['recompute'](v) + bm for k, v in scale.items()})
    report = {}
    for key in ('dual', 'ordinary'):
        index = db[key]
        index = index[np.isin(f[index[:, 0]], use)]
        groups = db['group'][index[:, 0]]
        report[key] = compare({k: margins(v, index) for k, v in scores.items()}, groups,
                              db['links'], key == 'dual')
        arms = report[key]['arms']
        print(key, len(groups), {k: round(v['mean'] * 100, 4) for k, v in arms.items()})
        if not small:
            check(arms['frozen']['wins'] == (3040 if key == 'dual' else 320852), 'Baseline mismatch')
    return dict(report, params=params)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.23 Document common bias',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary'):
            for key, stats in report[name]['arms'].items():
                value = stats['mean']
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
