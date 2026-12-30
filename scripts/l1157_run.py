"""Replay trained boundary decisions without changing any strength."""

import argparse
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l127_router import match
from l1116_masssplit import evaluate
from l1120_crossfit import check_split
from l1153_adapt import STEP, cost
from l1153_run import load, source, transform
from l1154_centered import actual
from l1155_finiteband import capture
from l1156_run import INPUTS as PRIOR
from l1157_slotonly import ARMS, NEW, RENAME, SEED, apply, displace, propose, restore, screen
from l1152_pairedzero import changes

PARENT = 'projection-v1156'
INPUTS = {**PRIOR, PARENT: 'fba95a956cfcfe18addffba99e3924362786f0b6793ac998d69316a13d157948'}


def config():
    files = ['l1-157-slotonly.md', 'l1157_slotonly.py', 'l1157_run.py', 'test_l1157.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, step=STEP)


def report(db, paired, scores, mask, table):
    result = {}
    raw = dict(ordinary=db['ordinary'], dual=db['dual'], agree=paired['agree'][0])
    for task, ix in raw.items():
        sub = ix[mask[ix[:, 0]]]
        output = result[task] = {}
        t = table[task]['arms']
        for a, b in [('live', 'update'), ('full', 'update'), ('random', 'update'),
                     ('shuffled', 'update'), ('update', 'multi')]:
            r = changes(scores[a], scores[b], sub)
            check(t[b][0][0] - t[a][0][0] == r['gain'] - r['drop'], 'Flip accounting')
            output[a + '_' + b] = r
    return result


def run(small):
    idle()
    db, paired, keys, q, d, tokens, frozen, refs, z = source()
    previous, archive = load(Path('..') / PARENT, 'data', 'fit')
    df = np.bincount(d.indices, minlength=d.shape[1])
    idle()
    model, _ = load_model()
    model.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    cols, a = capture(model, tokens, q, 'cuda')
    for k, v in archive.items():
        if k in refs:
            check(np.array_equal(v, refs[k]), 'Baseline')
        refs[RENAME.get(k, k)] = v
    _, weights = load(Path('..') / PARENT, 'weights', 'weights')
    scores = {**refs, **{k: np.full(len(keys), np.nan) for k in NEW}}
    records = {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        mat, lex = transform(d, z, frozen, label)
        prior = previous['history'][label]
        main = restore(tokens['h'], weights[label + '_main'], prior['main'])
        fake = restore(tokens['h'], weights[label + '_control'], prior['control'])
        shifts = dict(update=main, reverse=-main, shuffled=fake)
        encoded = actual(model, tokens, q, shifts, 'cuda')
        target = np.unique(keys[take, 0])
        train = dict(live=lex + match(q, mat, keys))
        traffic = {'live': cost(q, q, target, df)}
        actions, vanished = {}, {}
        for k, step in shifts.items():
            current = lex + match(encoded[k], mat, keys)
            check(np.array_equal(current[take], archive[k][take]), 'Held scores')
            train[RENAME[k]] = current
            _, values = capture(model, tokens, encoded[k], 'cuda', cols, step)
            actions[k] = propose(a, values)
            rows, old, _ = actions[k]
            vanished[k] = int(((values[rows, old] == 0.) & np.isin(rows, target)).sum())
            if k == 'update':
                actions['multi'] = propose(a, values, multi=True)
                actions['random'] = displace(actions[k], len(a))
        counts = {}
        for key, action in actions.items():
            x = apply(q, cols, a, action)
            train[key] = lex + match(x, mat, keys)
            scores[key][take] = train[key][take]
            traffic[key] = cost(q, x, target, df)
            n = int(np.isin(action[0], target).sum())
            check(n == traffic[key]['replaced'], 'Action count')
            counts[key] = len(action[0]) - n
        stats = evaluate(db, paired, train, ~take)
        for task, t in stats.items():
            for name, alias in RENAME.items():
                check(t['arms'][alias] == prior['stats']['tables'][task]['arms'][name], 'Training drift')
        table = evaluate(db, paired, scores, take)
        records[label] = dict(train=stats, counts=counts, vanished=vanished, tables=table,
                              traffic=traffic, flips=report(db, paired, scores, take, table))
        print(label, table['dual']['arms']['update'], traffic['update'], flush=True)

    active = np.isfinite(scores['update'])
    check(small or active.all(), 'Coverage')
    out = dict(history=records, gate={}, traffic={}, flips={}, peak=int(torch.cuda.max_memory_allocated()))
    for scope, mask in [('all', active), ('outside', active & (db['block'] != 0))]:
        rows = [h['traffic'] for k, h in records.items() if scope == 'all' or k != '0']
        traffic = {key: {j: sum(t[key][j] for t in rows) for j in rows[0][key]} for key in rows[0]}
        table = evaluate(db, paired, scores, mask)
        out['tables' if scope == 'all' else 'outside'] = table
        out['gate'][scope] = screen(table, traffic)
        out['traffic'][scope] = traffic
        out['flips'][scope] = report(db, paired, scores, mask, table)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.157 Frozen strengths',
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
