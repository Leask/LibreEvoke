"""Replay fixed directions at per-query matched movement on historical FIT."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l127_router import match
from l1116_masssplit import evaluate
from l1120_crossfit import check_split
from l1153_adapt import cost
from l1153_run import load, source, transform
from l1203_masscurve import encode, features
from l1204_matchedmotion import ARMS, FIELDS, STEPS, contrast, match_mass, move, summarize

BASE = Path('../masscurve-v1203')
SHA = 'ab35d810154753ade7d1567e47cd52af6d699ca9f34ede6b1ccf793472ede1a8'


def config():
    files = ['l1-204-matchedmotion.md', 'l1204_matchedmotion.py', 'l1204_run.py', 'test_l1204.py']
    check(digest(BASE / 'results/fit.json') == SHA, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={BASE.name: SHA}, model=SPEC['sha256'], fields=list(FIELDS), steps=STEPS)


def run(small):
    prior, old = load(BASE, 'data', 'fit')
    db, paired, keys, q, d, _, frozen, scores, z = source()
    for name, x in scores.items():
        check(np.array_equal(old[name], x), 'Score source')
    scores.update({k: old[k] for k in ('eligible', 'eligible_null', 'bridge')})
    scores.update({k: np.full(len(keys), np.nan) for k in ARMS})
    df = np.bincount(d.indices, minlength=d.shape[1])
    w = q.data.astype(float).reshape(-1, 64)
    f = features(w)
    history, cache = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        use = check_split(db, keys, [i])
        target = np.unique(keys[use, 0])
        doc, lex = transform(d, z, frozen, label)
        ref = prior['history'][label]['learned']
        b = np.array(ref['bridge']['beta'])
        bridge = encode(q, f, b)
        check(np.array_equal(bridge[target].data, old[label + '_bridge']), 'Bridge weights')
        check(np.array_equal((lex + match(bridge, doc, keys))[use], old['bridge'][use]), 'Bridge drift')
        goal = move(w[target], bridge[target].data.reshape(-1, 64))
        cache[label + '_goal'] = goal
        learned = {}
        for arm in ARMS:
            ray = -b if arm == 'reverse' else np.array(ref[arm]['beta'])
            result, scale = match_mass(w[target], f[target], ray, goal)
            candidate = q.copy()
            candidate.data.reshape(-1, 64)[target] = result
            scores[arm][use] = (lex + match(candidate, doc, keys))[use]
            traffic = cost(q, candidate, target, df)
            check(traffic == ref['bridge']['traffic'], 'Budget')
            actual = move(w[target], candidate[target].data.reshape(-1, 64))
            cache[label + '_' + arm] = np.column_stack([scale, actual])
            learned[arm] = dict(traffic=traffic, **summarize(goal, actual))
        table = evaluate(db, paired, scores, use)
        for arm, item in learned.items():
            win, net = table['dual']['arms'][arm]
            item.update(w=win[0], p=net[0])
        history[label] = dict(learned=learned, table=table)
        print(label, [(k, v['w'], v['p'], v['error']) for k, v in learned.items()], flush=True)
    active = np.isfinite(scores['neutral'])
    check(small or active.all(), 'Coverage')
    out = dict(history=history, gate={})
    for key, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        table = out[key] = evaluate(db, paired, scores, mask)
        labels = [k for k in history if key == 'tables' or k != '0']
        goal = np.concatenate([cache[k + '_goal'] for k in labels])
        reference = prior['history']['1']['table'] if small else prior[key]
        gate = out['gate'][key] = contrast(table, reference)
        for arm in ARMS:
            actual = np.concatenate([cache[k + '_' + arm][:, 1] for k in labels])
            gate[arm].update(summarize(goal, actual))
    out['matched'] = all(v['passed'] for r in out['gate'].values() for v in r.values())
    out['passed'] = out['matched'] and all(v['rank'] for r in out['gate'].values() for v in r.values())
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == history['1'], 'Pilot drift')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores, **cache)
        out['data'] = digest(path)
    return out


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.204 Matched motion',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name in ARMS:
                for field in FIELDS:
                    key = name + '_' + field
                    value = record['learned'][name][field]
                    expected.setdefault('matchedmotion-' + key, []).append(value)
                    task.get_logger().report_scalar('matchedmotion', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
