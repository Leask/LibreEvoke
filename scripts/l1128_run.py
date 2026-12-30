"""Equal movement sign transfer."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l123_run import prepare
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l127_router import match
from l149_role import predict
from l149_run import evidence
from l154_run import LEX, data
from l156_response import hits, stats
from l164_run import panel
from l1116_masssplit import evaluate
from l1120_crossfit import check_split
from l1124_softcells import design, screen
from l1128_orient import ARMS, NAMES, metric, orient, quantized

PARENT = '47577c934d4edec8304df73c76c663ddc76f6dbd97f8ec0202745c8816bd251d'
PRIOR = '2f7db3a7332f418fc628081e61662822c29c5fb6eab783eb228c0a7b4b12d1d6'


def config():
    files = ['l1-128-orient.md', 'l1128_orient.py', 'l1128_run.py', 'test_l1128.py']
    check(digest(Path('../spectrum-v1127/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../crossfit-v1120/results/fit.json')) == PRIOR, 'Reference')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR,
                lexical=LEX, arms=list(ARMS))


def run(small):
    db = prepare()
    _, paired, by = panel(db)
    q, d, _, keys = data(db)
    keys = keys.copy()
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    row, doc, term, role, _ = evidence(db)
    rr, atom, a, b = hits(q, d, keys)
    with chdir('../spectrum-v1127'):
        past = receipt('fit')['scores']['history']
    with chdir('../crossfit-v1120'):
        baseline = receipt('fit')['scores']['history']
    scores = {k: np.full(len(keys), np.nan) for k in ARMS}
    history = {}
    for i in ([1] if small else range(5)):
        held = check_split(db, keys, [i])
        label = str(i)
        w = np.asarray(by[label]['learned']['weights'])
        lex = predict(len(keys), row, doc, term, role, w)
        base = lex + db['sem']
        scores['lexical'][held] = base[held]
        rows = db['ordinary']
        take = held[rows[:, 0]]
        norm, slope, unit = metric(rows[~take], db['group'], base)
        _, test, _ = metric(rows[take], db['group'], base, unit)
        freq, dm = stats(d, keys[~held, 1])
        _, qm = stats(q, keys[~held, 0])
        directions = {}
        columns = {}
        refs = dict(doc=(freq, dm), query=(freq, qm))
        for side, left, right in [('doc', a, b), ('query', b, a)]:
            z = design((rr, atom, left, right), len(keys), refs[side], 'both')
            check(np.max(abs(z.sum(1) - db['sem'])) < 1.e-11, 'Baseline')
            for scope in ['all', 'core']:
                name = side + '_' + scope
                v = np.asarray(past[label][side]['source'][scope]['top'])
                directions[name] = v
                columns[name] = z @ v
        directions['scale'] = np.ones(9)
        columns['scale'] = db['sem']
        hp, target = orient(columns, norm, slope)
        for name in NAMES:
            side = 'query' if name.startswith('query') else 'doc'
            step = hp[name]['step']
            hp[name]['held_alignment'] = test(columns[name] * step)
            for sign, suffix in [(1, ''), (-1, '_neg')]:
                x = quantized(q if side == 'query' else d, refs[side], directions[name], sign * step)
                got = match(x, d, keys) if side == 'query' else match(q, x, keys)
                scores[name + suffix][held] = (lex + got)[held]
                hp[name]['actual' + suffix] = norm(got - db['sem'])
        tables = evaluate(db, paired, scores, held)
        for k, t in tables.items():
            old = baseline[label]['tables'][k]['arms']['lexical']
            check(t['arms']['lexical'] == old, 'Reference drift')
        history[label] = dict(target=target, scale=unit, models=hp, tables=tables)
        print(i, target, tables['dual']['arms']['scale'], flush=True)
    mask = np.isfinite(scores['lexical'])
    tables = evaluate(db, paired, scores, mask)
    outside = evaluate(db, paired, scores, mask & (db['block'] != 0))
    gates = {}
    for key in NAMES[:-1]:
        g = screen(tables, outside, key, ['scale', key + '_neg'])
        g['aligned'] = sum(r['models'][key]['held_alignment'] > 0. for r in history.values())
        g['passed'] = g['passed'] and g['aligned'] >= 4
        gates[key] = g
    return dict(history=history, tables=tables, outside=outside, screen=gates)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.128 Equal movement sign transfer',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary', 'agree'):
            for key, stats in report['tables'][name]['arms'].items():
                value = stats[0][1]
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
