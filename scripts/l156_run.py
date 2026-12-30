"""Cross-fit separable semantic calibration with fold-local soft supervision."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import prepare
from l127_router import match
from l147_run import evaluate
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l155_run import DENSE, teachers
from l156_response import codes, design, encode, fit, hits, replay, stats, targets

PARENT = '47e2733e789e6ef210cb99b3997a5e8821487f88eb42e487d8c3ab4442434e50'
SEED = 15601


def config():
    files = ['l1-56-response.md', 'l156_response.py', 'l156_run.py', 'test_l156.py']
    check(digest(Path('../mixture-v155/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, dense=DENSE, lexical=LEX, seed=SEED)


def sources(db):
    qwen, dense = teachers(db)
    with chdir('../mixture-v155'):
        mixture = receipt('fit')['scores']['history']
    with chdir('../calibrated-v150'):
        check(digest(OUT / 'fit.json') == LEX, 'Lexical lock')
        by = receipt('fit')['scores']['history']
    row, doc, q, role, _ = evidence(db)

    def scores(block):
        w = np.array(by[str(block)]['learned']['weights'])
        lex = predict(len(db['ids']), row, doc, q, role, w)
        coef = np.array(mixture[str(block)]['learned']['coef'])
        return lex, np.column_stack([db['sem'] + lex, dense, qwen]) @ coef

    return scores


def run(small):
    db = prepare()
    q, d, _, keys = data(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    n = len(keys)
    hit = hits(q, d, keys)
    source = sources(db)
    scores = dict(frozen=db['sem'] + db['bm'])
    history = {}
    for block in ([1] if small else np.unique(db['block'])):
        held = db['block'] == block
        train = keys[~held]
        lex, teacher = source(block)
        scores.setdefault('lexical', np.full(n, np.nan))[held] = (db['sem'] + lex)[held]
        scores.setdefault('teacher', np.full(n, np.nan))[held] = teacher[held]
        code = codes(hit, q, d, train)
        x = design(n, hit, code)
        check(np.allclose(x.sum(1), db['sem'], atol=1.e-12, rtol=0.), 'Design drift')
        rows, mass, goals = targets(db, held, teacher, SEED + int(block))
        hp = history[str(block)] = {}
        for mode, target in goals.items():
            curves, hp[mode] = fit(x, lex, rows, mass, target, mode == 'shared')
            sem = replay(n, hit, code, curves)
            if mode == 'learned':
                _, qm = stats(q, train[:, 0])
                df, dm = stats(d, train[:, 1])
                band = np.searchsorted([.02, .20], df, side='right')
                left = encode(q, band, qm, curves[0])
                right = encode(d, band, dm, curves[1])
                actual = match(left, right, keys[held])
                check(np.array_equal(sem[held], actual), 'FP16 score drift')
                hp[mode]['slots'] = [int(left.nnz), int(right.nnz)]
            scores.setdefault(mode, np.full(n, np.nan))[held] = (sem + lex)[held]
        print(block, hp['learned']['loss'])
    result = evaluate(db, scores, small)
    if not small:
        for k, counts in dict(teacher=(3269, 349651), lexical=(3047, 322995)).items():
            got = tuple(result[t]['arms'][k]['wins'] for t in ('dual', 'ordinary'))
            check(got == counts, 'Reference mismatch')
    return dict(result, history=history, matches=len(hit[0]))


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.56 Separable semantic curves',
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
