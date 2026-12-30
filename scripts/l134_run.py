"""Historical FIT-only sparse direction training and FP16 replay."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l122_contrast import intervene
from l123_run import compare, margins, prepare, universe
from l132_anchor import project
from l134_head import ARMS, SEED, feature_bank, train

PARENT = '6e65b0f87186a4438ddfac25557e1a2f159042e64213a8707c23fc5e590e22f5'


def config():
    files = ['l1-34-discrimination.md', 'l134_head.py', 'l134_run.py', 'test_l134.py']
    check(digest(Path('../reference-v133/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def features(db):
    with chdir('../exchange-v115'):
        _, f, raw, docs, _ = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Alignment')
    qi = np.searchsorted(f['ids'], pairs[:, 0])
    check(np.array_equal(f['ids'][qi], pairs[:, 0]), 'Invalid query')
    q = f['strength'].astype(float)
    slots = f['atoms'].astype(int)
    x = project(docs, pairs[:, 1], slots[qi])
    check(np.allclose((x * q[qi]).sum(1), db['sem'], atol=1.e-12, rtol=0.), 'Score drift')
    return x, qi, q, slots, docs


def run(small):
    db = prepare()
    x, qi, q, slots, docs = features(db)
    dual, ordinary = db['dual'], db['ordinary']
    scores = {k: np.full(len(x), np.nan) for k in ARMS}
    scores['frozen'] = db['sem'] + db['bm']
    report = {}
    coeff = {}
    for block in ([1] if small else np.unique(db['block'])):
        held = db['block'] == block
        train_q = np.zeros(len(q), bool)
        train_q[qi[~held]] = True
        check(not train_q[qi[held]].any(), 'Shared query')
        fit = np.unique(db['ids'][~held])
        check(not np.intersect1d(fit, db['ids'][held]).size, 'Shared document')
        z = feature_bank(q, slots, train_q, docs[fit])
        weights = train(x, z, q, qi, dual[~held[dual[:, 0]]],
                        ordinary[~held[ordinary[:, 0]]], db['group'])
        coeff[str(block)] = {k: v.tolist() for k, v in weights.items()}
        for key, w in weights.items():
            moved = intervene(q, z @ w)
            scores[key][held] = (x[held] * moved[qi[held]]).sum(1) + db['bm'][held]
        print(block, weights['learned'].round(4))

    for key, ix in [('dual', dual), ('ordinary', ordinary)]:
        if small:
            ix = ix[db['block'][ix[:, 0]] == 1]
        m = {k: margins(v, ix) for k, v in scores.items()}
        check(all(np.isfinite(v).all() for v in m.values()), 'Missing score')
        g = db['group'][ix[:, 0]]
        report[key] = compare(m, g, db['links'], key == 'dual')
        if not small:
            expected = 3040 if key == 'dual' else 320852
            check(report[key]['arms']['frozen']['wins'] == expected, 'Baseline drift')
        print(key, {k: round(v['mean'] * 100, 5) for k, v in report[key]['arms'].items()})
    return dict(report, weights=coeff)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.34 Intent direction fit',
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
