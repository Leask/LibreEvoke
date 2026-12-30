"""Precommitted FIT replay of a two-coefficient length student."""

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
from l1147_cone import tasks
from l1153_adapt import cost
from l1153_run import load, source, transform
from l1163_run import INPUTS as PRIOR
from l1164_radial import ARMS, FIXED, NEW, SEED, encode, feature, fit, objective, screen

PREVIOUS = 'slotonly-v1157'
INPUTS = {**PRIOR, 'crossspace-v1163': 'fbc68a699b02bd2cc19d2c91fd25213d11b24cb36ddca504020a75817dc73898'}


def config():
    files = ['l1-164-radial.md', 'l1164_radial.py', 'l1164_run.py', 'test_l1164.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED)


def run(small):
    db, paired, keys, q, d, _, frozen, refs, z = source()
    prior, scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    for name, x in refs.items():
        check(np.array_equal(x, scores[name]), 'Prior scores')
    scores.update({k: np.full(len(keys), np.nan) for k in NEW})
    check(set(scores) == set(ARMS), 'Methods')
    df = np.bincount(d.indices, minlength=d.shape[1])
    records = {}
    for i in ([1] if small else range(5)):
        label = str(i)
        rng = np.random.default_rng(SEED + i)
        take = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        sem = match(q, doc, keys)
        base = sem + lex
        check(np.array_equal(scores['live'][take], base[take]), 'Zero point')
        qa, da = keys.T
        target = np.unique(qa[take])
        fq, pq, mq = feature(q, qa[~take], rng)
        fd, pd, md = feature(doc, da[~take], rng)
        terms = tasks(db, paired, ~take)
        a, b, _ = terms[0]
        scale = float(np.sqrt(np.mean((base[a] - base[b]) ** 2)))
        check(scale > 0., 'Scale')
        beta, stats = fit(sem, lex, np.c_[fq[qa], fd[da]], terms, scale)
        ctrl, null = fit(sem, lex, np.c_[pq[qa], pd[da]], terms, scale)
        powers = dict(**FIXED, radial=beta, inverse=-beta, permuted=ctrl)
        actual = {'live': base}
        traffic = cost(q, q, target, df)
        clipped = {}
        for name, (lq, ld) in powers.items():
            x, u = encode(q, fq, lq)
            y, v = encode(doc, fd, ld)
            check(cost(q, x, target, df) == traffic, 'Query support')
            check(np.array_equal(y.indices, d.indices) and np.array_equal(y.indptr, d.indptr), 'Document support')
            clipped[name] = [u, v]
            actual[name] = lex + match(x, y, keys)
            scores[name][take] = actual[name][take]
        risk = {k: objective(s, terms, scale)[0] for k, s in actual.items()}
        train = evaluate(db, paired, actual, ~take)
        table = evaluate(db, paired, scores, take)
        check(table['dual']['arms']['live'] == prior['history'][label]['tables']['dual']['arms']['live'], 'Ranks')
        records[label] = dict(mu=[mq, md], beta=beta.tolist(), placebo=ctrl.tolist(), scale=scale,
                              stats=stats, null=null, train=train, risk=risk, tables=table,
                              traffic=traffic, clipped=clipped)
        print(label, beta.tolist(), table['dual']['arms']['radial'], flush=True)
    active = np.isfinite(scores['radial'])
    check(small or active.all(), 'Coverage')
    out = dict(history=records, gate={})
    for scope, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        table = evaluate(db, paired, scores, mask)
        out[scope] = table
        out['gate'][scope] = screen(table)
    out['passed'] = all(all(g.values()) for g in out['gate'].values())
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.164 Radial lengths',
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
