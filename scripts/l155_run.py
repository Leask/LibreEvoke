"""Measure the value of the strongest available offline labels on known FIT."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l115_run import inputs
from l123_run import prepare, universe
from l127_run import witness
from l131_dense import cosine, embeddings, stages
from l147_run import evaluate
from l149_role import predict
from l149_run import evidence
from l154_run import LEX
from l155_mixture import ARMS, examples, solve

PARENT = 'f85ce98ba4ba64ccabcd7df7adc79054bdf7fb68623dba7c997d3c861649e787'
DENSE = '2d1d9ba2c7c5a5fecafb099b3287ab893fddb55de20021a691b3582d0fd33f4c'


def config():
    files = ['l1-55-mixture.md', 'l155_mixture.py', 'l155_run.py', 'test_l155.py']
    check(digest(Path('../semantic-v154/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, dense=DENSE, lexical=LEX)


def teachers(db):
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    keys, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(keys[:, 1], db['ids']), 'Order')
    qwen = witness(db, keys)
    ids = np.union1d(db['ordinary'], db['dual'])
    with chdir('../dense-v131'):
        check(digest(OUT / 'ordinary.json') == DENSE, 'Dense lock')
        files = receipt('ordinary')['files']
        check(all((DATA / (n + '.npz')).is_file() for n in files), 'No re-encoding')
        shape = [range(n + 1) for n in keys.max(0)]
        tables, got = embeddings(None, stages(db, keys, 2), shape)
        check(files == got, 'Dense evidence')
    dense = np.full(len(keys), np.nan)
    dense[ids] = cosine(*tables, keys[ids])
    return qwen, dense


def run(small):
    db = prepare()
    qwen, dense = teachers(db)
    with chdir('../calibrated-v150'):
        check(digest(OUT / 'fit.json') == LEX, 'Lexical lock')
        by = receipt('fit')['scores']['history']
    row, doc, q, role, _ = evidence(db)
    n = len(db['ids'])
    scores = {k: np.full(n, np.nan) for k in (*ARMS, 'lexical')}
    scores.update(frozen=db['sem'] + db['bm'], dense=dense, qwen=qwen)
    history = {}
    for block in ([1] if small else np.unique(db['block'])):
        held = db['block'] == block
        w = np.array(by[str(block)]['learned']['weights'])
        lex = db['sem'] + predict(n, row, doc, q, role, w)
        scores['lexical'][held] = lex[held]
        values = np.column_stack([lex, dense, qwen])
        hp = history[str(block)] = {}
        for alone in (False, True):
            z, wt = examples(db, values, held, alone)
            for k, cols in ARMS.items():
                if alone != (k == 'ordinary_only'):
                    continue
                coef, log = solve(z, wt, cols)
                scores[k][held] = values[held] @ coef
                hp[k] = dict(coef=coef.tolist(), **log)
        print(block, hp['learned']['standardized'])
    result = evaluate(db, scores, small)
    if not small:
        for k, counts in dict(qwen=(3342, 338434), dense=(3066, 346623),
                              lexical=(3047, 322995)).items():
            got = tuple(result[t]['arms'][k]['wins'] for t in ('dual', 'ordinary'))
            check(got == counts, 'Reference mismatch')
    return dict(result, history=history)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.55 Offline target residual',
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
