"""Screen mixed-dyad training across historical FIT folds."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l147_run import evaluate
from l149_role import design, predict
from l149_run import evidence
from l154_run import LEX
from l164_dyad import ARMS, align, build, optimize

PARENT = '21804b2d39f8c27d70f6b4d11b2e7c2585fdacaf08ddced94b60ea1ecf5a6ecf'


def config():
    files = ['l1-64-dyad.md', 'l164_dyad.py', 'l164_run.py', 'test_l164.py']
    check(digest(Path('../action-v163/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX)


def panel(db):
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    keys, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    matched = align(db, keys, raw['family'])
    with chdir('../calibrated-v150'):
        check(digest(OUT / 'fit.json') == LEX, 'Lexical lock')
        by = receipt('fit')['scores']['history']
    return keys, matched, by


def evaluate_all(db, scores, small, matched):
    report = evaluate(db, scores, small)
    for k, (ix, ids) in matched.items():
        if small:
            ix = ix[db['block'][ix[:, 0]] == 1]
        m = {name: margins(v, ix) for name, v in scores.items()}
        check(all(np.isfinite(v).all() for v in m.values()), 'Missing score')
        report[k] = compare(m, db['group'][ix[:, 0]], db['links'], False)
        report[k]['dyads'] = len(np.unique(ids))
    if not small:
        for key, n in [('dual', 3047), ('ordinary', 322995)]:
            check(report[key]['arms']['lexical']['wins'] == n, 'L1.50 replay')
    return report


def run(small):
    db = prepare()
    keys, matched, by = panel(db)
    row, doc, query, role, _ = evidence(db)
    n = len(keys)
    x = design(n, row, doc * query, role)
    check(np.allclose(x.sum(1), db['bm'], rtol=0., atol=1.e-12), 'Lexical drift')
    z = np.column_stack([db['sem'], x])
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical', 'joint')}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        a, wt, tasks, counts = build(z, db, matched, held)
        hp = history[str(fold)] = dict(counts=counts)
        for k in (*ARMS, 'lexical', 'joint'):
            if k in ARMS:
                w, loss = optimize(a, wt, tasks, k)
                hp[k] = dict(weights=w.tolist(), loss=loss)
            else:
                ref = 'learned' if k == 'lexical' else k
                w = np.asarray(by[str(fold)][ref]['weights'])
            s = predict(n, row, doc, query, role, w)
            check(np.allclose(s, x @ w, atol=1.e-8, rtol=1.e-6), 'Projection')
            scores[k][held] = db['sem'][held] + s[held]
        print(fold, counts, hp['learned']['loss'])
    return dict(evaluate_all(db, scores, small, matched), history=history)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.64 Matched dyads',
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
