"""Old FIT screen: contrastive query-only regression before new panels."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l15_scale import verify_trace
from l19_head import bank
from l111_eval import interval
from l118_gap import ordinary
from l121_run import inputs
from l122_contrast import intervene, priority
from l122_features import ALPHA, labels, load


def pilot():
    a, b = labels('pilot', 'a'), labels('pilot', 'b')
    f = load('pilot')
    i, j = np.triu_indices(8, 1)
    signs = np.sign(b[:, i] - b[:, j]) * (b[:, j] >= 0)
    dual = signs[0::2] * signs[1::2] < 0
    score = (f['q'][:, None, :].astype(float) * f['x'][:, :8]).sum(2) + ALPHA * f['lex'][:, :8]
    hit = signs * (score[:, i] - score[:, j]) > 0
    check(len(a) == 256 and dual.sum() == 2, 'Pilot mismatch')
    return dict(dual=int(dual.sum()), won=int((hit[::2] & hit[1::2] & dual).sum()),
                support=int(np.sum(np.ptp(np.where(a >= 0, a, a[:, :1]), axis=1) > 0)))


def capacity():
    a, b = labels('dev', 'a'), labels('dev', 'b')

    def gaps(y):
        i, j = np.triu_indices(y.shape[1], 1)
        return np.sign(y[:, i] - y[:, j]) * (y[:, j] >= 0)

    sa, sb = gaps(a), gaps(b)
    dual = sb[::2] * sb[1::2] < 0
    opp = dual.any(1)
    regular = (sb != 0) & ~np.repeat(dual, 2, axis=0)
    active = (sa != 0).any(1)
    return dict(questions=int(dual.sum()), units=int(opp.sum()), ordinary=int(regular.sum()),
                ordinary_units=int(regular.reshape(len(opp), -1).any(1).sum()),
                both=int((opp & active[::2] & active[1::2]).sum()))


def features():
    f, db, data = inputs()
    with chdir('../cross-v111'):
        x, _, stats, _ = bank('cross', 'query')
    q = x[f['ids']]
    check((np.diff(q.indptr) == 64).all(), 'Width')
    check(np.array_equal(q.data.reshape(-1, 64), f['q']), 'Bank drift')
    info = stats.reshape(x.shape[0], 64, 4)[f['ids']].astype(float)
    return f, db, data, q.indices.reshape(-1, 64), info


def summarize(counts, links):
    keep = np.flatnonzero(counts['total'])
    _, ix = np.unique(links[keep], return_inverse=True)
    size = np.bincount(ix)
    out = {}
    for k, v in counts.items():
        if k == 'total':
            continue
        rate = v[keep] / counts['total'][keep]
        out[k] = dict(macro=float(rate.mean()), wins=int(v.sum()))
        for ref in ('frozen', 'strength', 'shuffle', 'rarity', 'mismatch'):
            if k == ref:
                continue
            diff = rate - counts[ref][keep] / counts['total'][keep]
            linked = np.bincount(ix, diff) / size
            out[k][ref] = dict(component=interval(diff), linked=interval(linked),
                               pooled=float((v.sum() - counts[ref].sum()) / counts['total'].sum()),
                               outside=float(diff[ix != size.argmax()].mean()))
    return dict(n=int(counts['total'].sum()), groups=len(keep), linked=len(size), arms=out)


def evaluate(f, db, data, values, select):
    row = f['row']
    test = select[row[::2]]
    check(np.array_equal(test, select[row[1::2]]), 'Split question')
    mask = ordinary(db) & select[data['row']]
    groups = f['group'][data['row'][mask]]
    n = len(f['links'])
    dual = dict(total=np.bincount(f['g'][test], minlength=n))
    general = dict(total=np.bincount(groups, minlength=n))
    for name in ['frozen', *values]:
        q = f['q']
        w = q if name == 'frozen' else intervene(q, values[name])
        # Evaluate exact sparse margins; do not perturb BM25.
        m = ((f['x'] / q[row]) * w[row]).sum(1) + f['alpha'] * f['lex'].ravel()
        hit = (m > 0).reshape(-1, 2).all(1)
        if name == 'frozen':
            check(np.array_equal(m > 0., (f['sem'] + f['alpha'] * f['lex']).ravel() > 0.), 'Replay')
        dual[name] = np.bincount(f['g'][test], hit[test], minlength=n)
        margin = data['gap'].copy()
        for start in range(0, len(margin), 8192):
            part = slice(start, start + 8192)
            delta = (w - q)[data['row'][part]]
            margin[part] += np.einsum('ij,ij->i', delta, data['x'][part])
        general[name] = np.bincount(groups, margin[mask] > 0., minlength=n)
    return dict(dual=summarize(dual, f['links']), ordinary=summarize(general, f['links']))


def config():
    names = ['l1-22-contrast.md', 'l122_contrast.py', 'l122_train.py']
    return dict(files={n: digest(Path(__file__).with_name(n)) for n in names},
                pilot=digest(OUT / 'pilot.json'), catalog=digest(OUT / 'catalog.json'),
                ridge=.1, seeds=[12209, 12210, 12211])


def run(f, db, data, ids, info, folds):
    values, weights = priority(f['q'], ids, info, f['row'], f['block'], folds)
    result = evaluate(f, db, data, values, np.isin(f['block'], folds))
    for name, stats in result.items():
        print(name, stats['n'], {k: round(v['macro'] * 100, 4) for k, v in stats['arms'].items()})
    return dict(result, weights=weights)


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'fit'])
    stage = parser.parse_args().stage
    path = OUT / (stage + '.json')
    check(not path.exists(), 'Existing results')
    if stage == 'smoke':
        report = run(*features(), [1])
        bind(path, dict(config=config(), pilot=pilot(), capacity=capacity(), result=report))
        return
    check(receipt('smoke')['config'] == config(), 'Smoke drift')
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.22 Intent contrast',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    metrics = {}
    try:
        task.connect(config())
        result = run(*features(), list(range(5)))
        for key in ('dual', 'ordinary'):
            for k, rec in result[key]['arms'].items():
                value = rec['macro']
                metrics[key + '-' + k] = [value]
                task.get_logger().report_scalar(key, k, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=metrics))
    bind(path, dict(config=config(), smoke=digest(OUT / 'smoke.json'), trace=trace, result=result))


if __name__ == '__main__':
    main()
