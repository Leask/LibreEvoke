"""Learn document-side response to common and contrasting preferences."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import prepare
from l127_router import match
from l147_run import evaluate
from l154_run import data
from l156_response import hits
from l156_run import PARENT as TEACHER, sources
from l160_common import ARMS, design, errors, roles, train

PARENT = 'ed246dc6fa3baa9c1846e4644521654e9da38830721ce34290adb2ca32809391'
SEED = 16001


def config():
    files = ['l1-60-common.md', 'l160_common.py', 'l160_run.py', 'test_l160.py']
    check(digest(Path('../axes-v159/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../mixture-v155/results/fit.json')) == TEACHER, 'Teacher')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, teacher=TEACHER, seed=SEED)


def run(small):
    db = prepare()
    q, d, loc, keys = data(db)
    n = len(keys)
    hit = hits(q, d, keys)
    row, _, left, right = hit
    source = sources(db)
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical')}
    scores['frozen'] = db['sem'] + db['bm']
    target = np.full(n, np.nan)
    history = {}
    for block in ([1] if small else np.unique(db['block'])):
        held = db['block'] == block
        lex, teacher = source(block)
        base = db['sem'] + lex
        scores['lexical'][held] = base[held]
        code = roles(d, loc, keys[~held, 1])
        x, pos = design(hit, d, keys, code)
        check(np.allclose(x.sum(1), db['sem'], rtol=0., atol=1.e-12), 'Semantic drift')
        sol, sigma = train(x, base, teacher, db, held, SEED + int(block))
        target[held] = sigma * teacher[held]
        history[str(block)] = dict(scale=sigma, params={k: w.tolist() for k, w in sol.items()})
        for k, w in sol.items():
            post = (right * (1. + w[code[pos]])).astype('e').astype(float)
            sem = np.bincount(row, left * post, minlength=n)
            if k == 'learned':
                doc = d.copy()
                doc.data[:] = (doc.data * (1. + w[code])).astype('e')
                check(np.all(doc.data > 0.) and np.isfinite(doc.data).all(), 'Lost posting')
                check(np.array_equal(match(q, doc, keys[held]), sem[held]), 'Factorization')
            scores[k][held] = (sem + lex)[held]
        print(block, sigma, sol['learned'].min(), sol['learned'].max())
    ix = db['dual']
    ix = ix[np.isfinite(target[ix[:, 0]])]
    fit = {k: errors(scores['lexical'], v, target, ix, db['group']) for k, v in scores.items()}
    report = evaluate(db, scores, small)
    if not small:
        check(len(ix) == 14987, 'Missing targets')
        for task, n in [('dual', 3047), ('ordinary', 322995)]:
            check(report[task]['arms']['lexical']['wins'] == n, 'Lexical drift')
    return dict(report, history=history, errors=fit)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.60 Common preference transfer',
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
