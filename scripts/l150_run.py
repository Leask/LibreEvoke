"""Relearn lexical roles with one nuisance scale for the whole fit."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import prepare
from l147_run import evaluate
from l149_role import design, predict
from l149_run import evidence
from l150_calibrated import ARMS, train

PARENT = 'f2d57e88b88f1b636b4bf46a16a5e2a1fa17988340ab976a2b67e3e7695cc545'


def config():
    files = ['l1-50-calibrated.md', 'l150_calibrated.py', 'l150_run.py', 'test_l150.py']
    check(digest(Path('../role-v149/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=14901)


def run(small):
    db = prepare()
    row, doc, query, actual, perm = evidence(db)
    n = len(db['block'])
    x = design(n, row, doc * query, actual)
    noise = design(n, row, doc * query, perm)
    check(np.allclose(x.sum(1), db['bm'], rtol=0., atol=1.e-12), 'Lexical drift')
    check(np.allclose(noise.sum(1), db['bm'], rtol=0., atol=1.e-12), 'Shuffle drift')
    scores = {k: np.full(n, np.nan) for k in ARMS}
    scores['frozen'] = db['sem'] + db['bm']
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        hp = history[str(fold)] = {}
        for k in ARMS:
            z, roleset = (noise, perm) if k == 'shuffled' else (x, actual)
            w, loss = train(db['sem'], z, db, ~held, k)
            s = predict(n, row, doc, query, roleset, w)
            check(np.allclose(s, z @ w, atol=1.e-8, rtol=1.e-6), 'Projection')
            scores[k][held] = db['sem'][held] + s[held]
            hp[k] = dict(weights=w.tolist(), **loss)
        print(fold, hp['learned']['loss'])
    return dict(evaluate(db, scores, small), history=history, hits=len(row))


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.50 Calibrated role fit',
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
