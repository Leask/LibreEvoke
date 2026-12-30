"""Fit a lexical role model without product or query neighbors at scoring."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from l1_encode import bind, check, digest
from l14_data import US
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import prepare, universe
from l129_fields import FIELDS, catalog
from l147_run import evaluate
from l149_role import ARMS, design, predict, roles, train

PARENT = '65132b31caf57b7e0736f5653520b7642640447e1cc7a15981bbdffa6f7f0b12'


def config():
    files = ['l1-49-role.md', 'l149_role.py', 'l149_run.py', 'test_l149.py']
    check(digest(Path('../agreement-v148/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=14901)


def evidence(db):
    with chdir('../exchange-v115'):
        src, f, raw, _, d = inputs()
    edge = raw['edges'].astype(int)
    keys, _, _ = universe(raw['rows'], edge)
    check(np.array_equal(keys[:, 1], db['ids']), 'Order')
    q = src[2][0]
    path, ids, titles, vocab = catalog(edge, q, d)
    selected = {ids[j]: j for j in np.unique(keys[:, 1])}
    rows = pq.read_table(path, columns=['product_id'] + FIELDS, use_threads=False,
                         filters=US[:1] + [('product_id', 'in', list(selected))])
    actual = np.full((d.nnz, 3), -1, dtype='i')
    perm = actual.copy()
    for pid, *fields in zip(*rows.to_pydict().values(), strict=True):
        j = selected.pop(pid)
        idx = slice(*d.indptr[j:j + 2])
        code = {vocab[t]: r for t, r in roles(titles[j], fields).items() if t in vocab}
        if len(d.indices[idx]):
            actual[idx] = [code[i] for i in d.indices[idx]]
            perm[idx] = np.random.default_rng(14901 + j).permutation(actual[idx])
    check(not selected, 'Missing field')
    lookup = d.copy().astype('int64')
    lookup.data = np.arange(d.nnz) + 1
    hits = q[keys[:, 0]].sign().multiply(lookup[keys[:, 1]]).tocoo()
    row = hits.row
    pos = hits.data.astype(int) - 1
    check((actual[pos] >= 0).all() and (pos >= 0).all(), 'Missing term')
    query = np.asarray(q[keys[row, 0], hits.col]).ravel().astype(float) * float(f['alpha'])
    return row, d.data[pos].astype(float), query, actual[pos], perm[pos]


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
            hp[k] = dict(weights=w.tolist(), loss=loss)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.49 Title role fit',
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
