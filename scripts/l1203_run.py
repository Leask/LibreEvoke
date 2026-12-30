"""Fit a conditional query-only curve and evaluate paired US FIT scores."""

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
from l1197_run import INPUTS as PRIOR
from l1202_crosscodes import SIZE, unpack
from l1203_masscurve import ARMS, FIELDS, LIMIT, RIDGE, SEED, STEPS, design, encode, features, screen, train

BASE = Path('../crosscodes-v1202')
INPUTS = {**PRIOR, BASE.name: 'ed693c97ccd114cde8bb4659da57880a1dd8b1607f143a4f109de7db8b52dfea'}


def config():
    files = ['l1-203-masscurve.md', 'l1203_masscurve.py', 'l1203_run.py', 'test_l1203.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], fields=list(FIELDS), limit=LIMIT,
                steps=STEPS, ridge=RIDGE, seed=SEED, n=SIZE * 2)


def external():
    src = json.loads((BASE / 'results/fit.json').read_text())['scores']
    check(src['passed'], 'Source failed')
    tables, scales = [], {}
    rng = np.random.default_rng(SEED)
    y = []
    for loc in ('es', 'jp'):
        path = BASE / 'data' / (loc + '.npz')
        check(digest(path) == src['hashes'][loc], 'Source changed')
        with np.load(path, allow_pickle=False) as z:
            q = unpack(z['qi'], z['qw'])
            d = unpack(z['di'], z['dw'])
            sign = z['orientation']
        ids = np.arange(2 * SIZE)
        wins = ids ^ np.repeat(sign < 0, 2)
        data, scales[loc] = design(q, d, ids, wins, wins ^ 1)
        check((data[:, 0] > 0.).sum() == src['history'][loc]['positive'], 'Sign')
        tables.append(data)
        y.append(rng.permutation(np.arange(SIZE) % 2))
    return np.vstack(tables), np.concatenate(y), scales


def domestic(db, keys, q, d, held, fold):
    ix = db['dual']
    train_ids = np.flatnonzero(~held[ix[:, 0]])
    pick = np.random.default_rng(SEED + fold).choice(train_ids, 2 * SIZE, replace=False)
    rows = ix[pick]
    check(not held[rows].any(), 'Crossing')
    a, b = rows[:, ::2].ravel(), rows[:, 1::2].ravel()
    check(np.array_equal(keys[a, 0], keys[b, 0]), 'Mixed queries')
    data, temp = design(q, d, keys[a, 0], keys[a, 1], keys[b, 1])
    links = db['links'][db['group'][a]]
    return data, pick, dict(temp=temp, queries=len(np.unique(keys[a, 0])),
                            docs=len(np.unique(keys[a, 1])), links=len(np.unique(links)))


def run(small):
    extra, random, scales = external()
    db, paired, keys, q, d, _, frozen, scores, z = source()
    basis = features(q.data.reshape(-1, 64))
    check(np.array_equal(encode(q, basis, np.zeros(3)).data, q.data), 'FP16 zero')
    prior, old = load(Path('../eligible-v1182'), 'data', 'fit')
    for name, x in scores.items():
        check(np.array_equal(old[name], x), 'Source drift')
    scores.update({k: old[k] for k in ('eligible', 'eligible_null')})
    scores.update({k: np.full(len(keys), np.nan) for k in ARMS})
    df = np.bincount(d.indices, minlength=d.shape[1])
    history, cache = {}, dict(extra=extra, flips=random)
    for i in ([1] if small else range(5)):
        label = str(i)
        use = check_split(db, keys, [i])
        target = np.unique(keys[use, 0])
        doc, lex = transform(d, z, frozen, label)
        base = lex + match(q, doc, keys)
        check(np.array_equal(base[use], scores['live'][use]), 'Zero drift')
        local, pick, exposure = domestic(db, keys, q, d, use, i)
        cache[label + '_local'] = local
        cache[label + '_rows'] = pick
        targets = dict(neutral=np.full(len(extra), .5), random=random)
        learned = {}
        for arm in ARMS:
            data = local if arm == 'domestic' else extra
            b, r = train(data, targets.get(arm, np.ones(len(data))))
            candidate = encode(q, basis, b)
            pred = lex + match(candidate, doc, keys)
            scores[arm][use] = pred[use]
            traffic = cost(q, candidate, target, df)
            check(traffic == prior['history'][label]['traffic'], 'Posting budget')
            before, after = q[target].data.astype(float), candidate[target].data.astype(float)
            r.update(traffic=traffic, motion=float(abs(after - before).sum() / before.sum()),
                     changed=int((after != before).sum()))
            cache[label + '_' + arm] = after.astype('e')
            learned[arm] = r
        table = evaluate(db, paired, scores, use)
        history[label] = dict(learned=learned, table=table, exposure=exposure)
        print(label, learned['bridge'], table['dual']['arms']['bridge'], flush=True)
    active = np.isfinite(scores['bridge'])
    check(small or active.all(), 'Coverage')
    out = dict(history=history, scales=scales, gate={})
    for key, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        out[key] = evaluate(db, paired, scores, mask)
        out['gate'][key] = screen(out[key])
    out['passed'] = all(all(s.values()) for s in out['gate'].values())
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.203 Conditional mass curve',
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
                    expected.setdefault('masscurve-' + key, []).append(value)
                    task.get_logger().report_scalar('masscurve', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
