"""Measure held score and posting counts for ordered phrase substitution."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import prepare
from l126_witness import texts
from l127_router import match
from l147_run import evaluate
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l161_shingle import channel, cost, matrix, remove, train

PARENT = '3f89c821237667ebc6656ee345ced3c66a2914ce5d6a5dce3e8b7ad09c9d84d1'


def config():
    files = ['l1-61-shingle.md', 'l161_shingle.py', 'l161_run.py', 'test_l161.py']
    check(digest(Path('../common-v160/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX)


def inputs(db):
    q, d, _, keys = data(db)
    raw, queries, titles = texts(db)
    ids = np.unique(raw[:, 0])
    products = np.unique(raw[:, 1])
    keys[:, 0] = np.searchsorted(ids, keys[:, 0])
    check(np.array_equal(ids[keys[:, 0]], raw[:, 0]), 'Query order')
    check(np.array_equal(products[keys[:, 1]], raw[:, 1]), 'Document order')
    q = q[ids]
    vocab = {}
    qt = channel((queries[i] for i in ids), np.diff(q.indptr), 3, vocab)
    dt = channel((titles[i] for i in products), np.diff(d.indptr), 8, vocab)
    rev = channel((titles[i] for i in products), np.diff(d.indptr), 8, vocab, True)
    check(np.array_equal(dt[1], rev[1]), 'Unequal slot budgets')
    return (q, d, keys, *(matrix(v, len(vocab)) for v in (qt, dt, rev)))


def cut(q, d, qt, dt, train_keys):
    def df(x, ids):
        use = x[np.unique(ids)]
        return np.bincount(use.indices, minlength=x.shape[1])

    a = remove(q, np.diff(qt.indptr), df(d, train_keys[:, 1]))
    b = remove(d, np.diff(dt.indptr), df(q, train_keys[:, 0]))
    return a, b


def run(small):
    db = prepare()
    q, d, keys, qt, dt, reverse = inputs(db)
    row, dw, qw, role, _ = evidence(db)
    with chdir('../calibrated-v150'):
        check(digest(OUT / 'fit.json') == LEX, 'Lexical lock')
        prior = receipt('fit')['scores']['history']
    hits = match(qt, dt, keys)
    control = match(qt, reverse, keys)
    scores = dict(frozen=db['sem'] + db['bm'])
    n = len(keys)
    history = {}
    for block in ([1] if small else np.unique(db['block'])):
        held = db['block'] == block
        w = np.array(prior[str(block)]['learned']['weights'])
        lex = predict(n, row, dw, qw, role, w)
        a, b = cut(q, d, qt, dt, keys[~held])
        full = db['sem'] + lex
        trimmed = match(a, b, keys) + lex
        iq, idoc = map(np.unique, keys[held].T)
        info = history[str(block)] = dict(original=cost(q[iq], d[idoc]), trimmed=cost(a[iq], b[idoc]),
                                         phrases=cost(qt[iq], dt[idoc]), reverse=cost(qt[iq], reverse[idoc]))
        scores.setdefault('lexical', np.full(n, np.nan))[held] = full[held]
        scores.setdefault('deletion', np.full(n, np.nan))[held] = trimmed[held]
        coef = info['weights'] = {}
        for k in ('learned', 'reverse', 'unbudgeted', 'joint'):
            signal = control if k == 'reverse' else hits
            origin = full if k == 'unbudgeted' else trimmed
            coef[k] = train(origin, signal, db, held, k == 'joint')
            val = (origin + coef[k] * signal)[held]
            if k == 'learned':
                left = sparse.hstack([a, qt * coef[k]], format='csr')
                right = sparse.hstack([b, dt], format='csr')
                replay = match(left, right, keys[held]) + lex[held]
                check(np.allclose(val, replay, atol=1.e-12, rtol=0.), 'Projection')
                val = replay
            scores.setdefault(k, np.full(n, np.nan))[held] = val
        print(block, info)
    report = evaluate(db, scores, small)
    if not small:
        for task, expected in [('dual', 3047), ('ordinary', 322995)]:
            check(report[task]['arms']['lexical']['wins'] == expected, 'Lexical replay')
    return dict(report, history=history, distinct=len(np.unique(dt.indices)),
                slots=[int(x.nnz) for x in (q, d, qt, dt)],
                hits=[int(np.count_nonzero(x)) for x in (hits, control)])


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.61 Replace slots with ordered pairs',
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
