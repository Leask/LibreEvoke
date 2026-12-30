"""Test feasible-first NOOP-relative posting effects on historical FIT."""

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
from l168_run import states
from l1173_sloteffect import (SEED, center, choose, effects, encode, fit, prepare_hits,
                             response, verify)
from l1179_run import INPUTS as PRIOR
from l1178_atomcenter import tail
from l1180_actionvalue import ARMS, NEW, compare, record, scale, screen, select

PREVIOUS = 'sloteffect-v1173'
INPUTS = {**PRIOR, 'witness-v1179': '30431e6b5ff18eb52e324ca159309ce92ad4a56483995d5226c3a3d3ecd550a2'}


def config():
    files = ['l1-180-actionvalue.md', 'l1180_actionvalue.py', 'l1180_run.py', 'test_l1180.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, fraction=.25)


def run(small):
    db, paired, keys, q, d, _, frozen, refs, z = source()
    prior, original_scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    _, scores = load(Path('../atomcenter-v1178'), 'data', 'fit')
    for name, x in original_scores.items():
        check(np.array_equal(x, scores[name]), 'Frozen proposals')
    for name, x in refs.items():
        check(np.array_equal(x, scores[name]), 'Prior scores')
    scores.update({k: np.full(len(keys), np.nan) for k in NEW})
    check(set(scores) == set(ARMS), 'Methods')
    df = np.bincount(d.indices, minlength=d.shape[1])
    token, owner, h = states(d, np.unique(db['ids']), 'document')
    records, actions = {}, {}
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
        weight_b, common = center(doc, token, owner, pos, effect[0] + effect[1])
        check(np.array_equal(weight_b, weight), 'Token distribution')
        b, b_norm = fit(h, owner, common, mask, SEED + i)
        check(np.array_equal(norm, prior['history'][label]['norm']), 'Prior supervision')
        original = response(h, owner, weight, heads)[:, :8]
        check(events == prior['history'][label]['events'], 'Credit events')
        proposal = choose(doc, token, original)
        mat, _ = encode(doc, token, proposal, True)
        prior_score = lex + match(q, mat, keys)
        check(np.array_equal(prior_score[take], scores['effect'][take]), 'Original ranks')
        values = response(h, owner, weight, scale(b, b_norm, np.tile(norm[:8], 2)))
        avg = values[:, :8]
        choices = dict(joint_value=select(doc, token, original, avg),
                       feasible_sign=select(doc, token, original, 0.),
                       negative_common=select(doc, token, original, -avg),
                       null_common=select(doc, token, original, values[:, 8:]),
                       late_veto=select(doc, token, original, avg, False))
        choices['value_reverse'] = choices['joint_value']
        ids = np.unique(keys[take, 1])
        check(not mask[ids].any(), 'Held items')
        chosen = {'effect': proposal, **choices}
        for name, choice in chosen.items():
            sign = -1 if name == 'value_reverse' else 1
            actions[label + '_' + name] = sign * record(doc, choice, ids)
        old = actions[label + '_effect']
        changes = {name: compare(old, actions[label + '_' + name]) for name in NEW}
        actual = {'live': base, 'effect': prior_score}
        count, health = {}, {}
        for name in NEW:
            mat, count[name] = encode(doc, token, choices[name], True, name == 'value_reverse')
            actual[name] = lex + match(q, mat, keys)
            scores[name][take] = actual[name][take]
            health[name] = tail(db, take, base, actual[name])
        health['effect'] = tail(db, take, base, prior_score)
        traffic = cost(q, q, target, df)
        check(traffic == prior['history'][label]['traffic'], 'Traffic')
        train = evaluate(db, paired, actual, ~take)
        table = evaluate(db, paired, scores, take)
        r = train['dual']['arms']
        gain = r['joint_value'][0][0] - r['live'][0][0]
        records[label] = dict(norm=b_norm.tolist(), health=health, samples=samples, support=support,
                              changes=changes, items=len(ids),
                              train=train, tables=table, moves=count, traffic=traffic, gain=gain)
        print(label, count, gain, table['dual']['arms']['joint_value'], flush=True)
    active = np.isfinite(scores['joint_value'])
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
        path = DATA / 'actions.npz'
        with path.open('xb') as stream:
            np.savez(stream, **actions)
        out['actions'] = digest(path)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.180 NOOP-relative action alignment',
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
