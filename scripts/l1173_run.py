"""Precommitted FIT replay of direct finite token effects."""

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
from l1147_cone import tasks
from l168_run import PARENT, states
from l1172_run import INPUTS as PRIOR
from l1173_sloteffect import (ARMS, NEW, SEED, center, choose, effects, encode, fit,
                             prepare_hits, response, screen, verify)

PREVIOUS = 'slotchoice-v1171'
INPUTS = {**PRIOR, 'slotaxes-v1172': '646d2816048bd8c37b4585df338483a2578073e1b011c267c341f3a13b8be6b6',
          'basis-v167': PARENT}


def config():
    files = ['l1-173-sloteffect.md', 'l1173_sloteffect.py', 'l1173_run.py', 'test_l1173.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, fraction=.25)


def run(small):
    db, paired, keys, q, d, _, frozen, refs, z = source()
    prior, scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    for name, x in refs.items():
        check(np.array_equal(x, scores[name]), 'Prior scores')
    scores.update({k: np.full(len(keys), np.nan) for k in NEW})
    check(set(scores) == set(ARMS), 'Methods')
    df = np.bincount(d.indices, minlength=d.shape[1])
    token, owner, h = states(d, np.unique(db['ids']), 'document')
    records = {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        sem = match(q, doc, keys)
        base = sem + lex
        check(np.array_equal(scores['live'][take], base[take]), 'Zero point')
        target = np.unique(keys[take, 0])
        terms = tasks(db, paired, ~take)
        design, pos, delta = prepare_hits(q, doc, keys, take)
        effect, events = effects(design, delta, terms, sem, lex)
        samples = verify(q, doc, keys, terms, sem, lex, pos, delta, effect)
        contrast = effect[0] - effect[1]
        support = np.count_nonzero(contrast, axis=0).tolist()
        weight, coef = center(doc, token, owner, pos, contrast)
        mask = np.zeros(d.shape[0], bool)
        mask[keys[~take, 1]] = True
        heads, norm = fit(h, owner, coef, mask, SEED + i)
        values = response(h, owner, weight, heads)
        chosen = choose(doc, token, values[:, :8])
        control = choose(doc, token, values[:, 8:])
        actual, count = {'live': base}, {}
        for name in NEW:
            rule = control if name == 'token_null' else chosen
            mat, count[name] = encode(doc, token, rule, name != 'disagree', name == 'effect_reverse')
            actual[name] = lex + match(q, mat, keys)
            scores[name][take] = actual[name][take]
        traffic = cost(q, q, target, df)
        check(traffic == prior['history'][label]['traffic'], 'Traffic')
        train = evaluate(db, paired, actual, ~take)
        table = evaluate(db, paired, scores, take)
        r = train['dual']['arms']
        gain = r['effect'][0][0] - r['live'][0][0]
        records[label] = dict(norm=norm.tolist(), events=events, samples=samples, support=support,
                              train=train, tables=table, moves=count, traffic=traffic, gain=gain)
        print(label, count, gain, table['dual']['arms']['effect'], flush=True)
    active = np.isfinite(scores['effect'])
    check(small or active.all(), 'Coverage')
    out = dict(history=records, gate={})
    for scope, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        table = evaluate(db, paired, scores, mask)
        out[scope] = table
        out['gate'][scope] = screen(table)
    out['train_ok'] = all(r['gain'] > 0 for r in records.values())
    out['passed'] = out['train_ok'] and all(all(g.values()) for g in out['gate'].values())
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.173 Signed finite effect',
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
