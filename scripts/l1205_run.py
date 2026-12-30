"""Matched objective replacement, development comparisons only."""

import argparse
import json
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
from l1202_crosscodes import SIZE, unpack
from l1203_masscurve import LIMIT, RIDGE, SEED, STEPS, encode, features
from l1203_run import BASE, INPUTS as PRIOR
from l1204_matchedmotion import ARMS as CONTROLS
from l1204_matchedmotion import match_mass, move, summarize
from l1205_pairedcurve import ARMS, FIELDS, design, explain, judge, train

CURVE = Path('../masscurve-v1203')
MATCH = Path('../matchedmotion-v1204')
INPUTS = {
    **PRIOR,
    CURVE.name: 'ab35d810154753ade7d1567e47cd52af6d699ca9f34ede6b1ccf793472ede1a8',
    MATCH.name: '86ead7faf266e517515b9b5945a027400b1a653029fc268e541b85d0f7563176',
}


def config():
    files = ['l1-205-pairedcurve.md', 'l1205_pairedcurve.py', 'l1205_run.py', 'test_l1205.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], fields=list(FIELDS), limit=LIMIT,
                steps=STEPS, ridge=RIDGE, seed=SEED, n=SIZE * 2)


def external(meta, old):
    src = json.loads((BASE / 'results/fit.json').read_text())['scores']
    tables = []
    for i, loc in enumerate(('es', 'jp')):
        path = BASE / 'data' / (loc + '.npz')
        check(digest(path) == src['hashes'][loc], 'Source changed')
        with np.load(path, allow_pickle=False) as z:
            q = unpack(z['qi'], z['qw'])
            d = unpack(z['di'], z['dw'])
            sign = z['orientation']
        ids = np.arange(2 * SIZE)
        wins = ids ^ np.repeat(sign < 0, 2)
        ref = old['extra'][i * SIZE:(i + 1) * SIZE]
        tables.append(design(q, d, ids, wins, meta['scales'][loc], ref))
    return np.vstack(tables)


def run(small):
    meta, old = load(CURVE, 'data', 'fit')
    previous, paired_cache = load(MATCH, 'data', 'fit')
    check(previous['matched'], 'Movement gate')
    extra = external(meta, old)
    db, paired, keys, q, d, _, frozen, scores, z = source()
    for name in ('eligible', 'eligible_null', 'bridge'):
        scores[name] = old[name]
    for k, x in scores.items():
        check(np.array_equal(x, paired_cache[k]), 'Reference drift')
    refs = list(scores)
    for k in CONTROLS:
        scores['prior_' + k] = paired_cache[k]
    for k in ARMS:
        scores[k] = np.full(len(keys), np.nan)
        scores['equal_' + k] = np.full(len(keys), np.nan)
    df = np.bincount(d.indices, minlength=d.shape[1])
    w = q.data.astype(float).reshape(-1, 64)
    f = features(w)
    history, cache = {}, dict(extra=extra)
    for i in ([1] if small else range(5)):
        label = str(i)
        use = check_split(db, keys, [i])
        target = np.unique(keys[use, 0])
        doc, lex = transform(d, z, frozen, label)
        check(np.array_equal((lex + match(q, doc, keys))[use], scores['live'][use]), 'Baseline')
        rows = db['dual'][old[label + '_rows']]
        check(not use[rows].any(), 'Training leakage')
        wins = keys[rows[:, ::2].ravel()]
        record = meta['history'][label]
        temp = record['exposure']['temp']
        local = design(q, d, wins[:, 0], wins[:, 1], temp, old[label + '_local'])
        cache[label + '_local'] = local
        goal = paired_cache[label + '_goal']
        y = dict(neutral=np.full(len(extra), .5), random=old['flips'])
        learned = {}
        for arm in ARMS:
            data = local if arm == 'domestic' else extra
            b, r = train(data, y.get(arm, np.ones(len(data))))
            natural = encode(q, f, b)
            adjusted = q.copy()
            after, scale = match_mass(w[target], f[target], b, goal)
            adjusted.data.reshape(-1, 64)[target] = after
            actual = move(w[target], after)
            cache[label + '_' + arm] = np.column_stack([scale, actual])
            r.update(summarize(goal, actual))
            r['motion'] = float(move(w[target], natural[target].data.reshape(-1, 64)).sum() / w[target].sum())
            for key, model in ((arm, natural), ('equal_' + arm, adjusted)):
                traffic = cost(q, model, target, df)
                check(traffic == record['learned']['bridge']['traffic'], 'Budget')
                scores[key][use] = (lex + match(model, doc, keys))[use]
            r['traffic'] = traffic
            learned[arm] = r
        table = evaluate(db, paired, scores, use)
        history[label] = dict(learned=learned, table=table)
        print(label, learned['joint']['motion'], table['dual']['arms']['joint'], flush=True)
    active = np.isfinite(scores['joint'])
    check(small or active.all(), 'Coverage')
    out = dict(history=history, gate={}, attribution={}, movement={})
    for key, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        table = out[key] = evaluate(db, paired, scores, mask)
        labels = [k for k in history if key == 'tables' or k != '0']
        goal = np.concatenate([paired_cache[k + '_goal'] for k in labels])
        movement = out['movement'][key] = {}
        for arm in ARMS:
            actual = np.concatenate([cache[k + '_' + arm][:, 1] for k in labels])
            movement[arm] = summarize(goal, actual)
        more = ['prior_' + k for k in CONTROLS] + ['equal_' + k for k in ARMS[1:]]
        out['gate'][key] = dict(natural=judge(table, 'joint', refs + list(ARMS[1:])),
                                equal=judge(table, 'equal_joint', refs + more))
        rows = db['dual'][mask[db['dual'][:, 0]]]
        out['attribution'][key] = {k: explain(rows, scores['live'], scores[k])
                                   for k in ('joint', 'equal_joint')}
    out['matched'] = all(v['passed'] for r in out['movement'].values() for v in r.values())
    ok = all(all(g.values()) for r in out['gate'].values() for g in r.values())
    out['passed'] = out['matched'] and ok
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.205 Bilateral mass loss',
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
                    expected.setdefault('pairedcurve-' + key, []).append(value)
                    task.get_logger().report_scalar('pairedcurve', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
